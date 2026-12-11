// Machine profile reader + tuning policy (task 033). See llama-tune-profile.h and
// tools/snb-tune/PROFILE.md.
//
// No dependency on ggml/llama/logging on purpose: `tests/test-tune-profile.cpp` links this file
// alone, so the policy runs under the ISA oracle in a fraction of a second.
#include "llama-tune-profile.h"

#include <cctype>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------
// minimal JSON reader (the profile is written by llama-snb-tune; we only need reading)
// ---------------------------------------------------------------------------------------------

namespace {

struct JValue {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };

    Type        type = NUL;
    bool        b    = false;
    double      num  = 0.0;
    std::string str;
    std::vector<JValue> arr;
    std::vector<std::pair<std::string, JValue>> obj;

    const JValue * find(const char * key) const {
        if (type != OBJ) {
            return nullptr;
        }
        for (const auto & kv : obj) {
            if (kv.first == key) {
                return &kv.second;
            }
        }
        return nullptr;
    }
};

struct JParser {
    const char * p   = nullptr;
    const char * end = nullptr;
    std::string  err;

    explicit JParser(const std::string & text) {
        p   = text.c_str();
        end = p + text.size();
    }

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
            ++p;
        }
    }

    bool fail(const char * what) {
        if (err.empty()) {
            err = what;
        }
        return false;
    }

    bool literal(const char * lit) {
        const size_t n = std::strlen(lit);
        if (static_cast<size_t>(end - p) < n || std::strncmp(p, lit, n) != 0) {
            return false;
        }
        p += n;
        return true;
    }

    bool parse_string(std::string & out) {
        if (p >= end || *p != '"') {
            return fail("expected a string");
        }
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            char c = *p++;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p >= end) {
                return fail("truncated escape");
            }
            const char e = *p++;
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    // the profile only carries ASCII; keep a placeholder for anything else
                    if (end - p < 4) {
                        return fail("truncated \\u escape");
                    }
                    unsigned cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = p[i];
                        cp <<= 4;
                        if (h >= '0' && h <= '9')      { cp |= static_cast<unsigned>(h - '0'); }
                        else if (h >= 'a' && h <= 'f') { cp |= static_cast<unsigned>(h - 'a' + 10); }
                        else if (h >= 'A' && h <= 'F') { cp |= static_cast<unsigned>(h - 'A' + 10); }
                        else { return fail("bad \\u escape"); }
                    }
                    p += 4;
                    out.push_back(cp < 0x80 ? static_cast<char>(cp) : '?');
                } break;
                default: return fail("bad escape");
            }
        }
        if (p >= end) {
            return fail("unterminated string");
        }
        ++p; // closing quote
        return true;
    }

    bool parse_number(double & out) {
        const char * start = p;
        if (p < end && (*p == '-' || *p == '+')) {
            ++p;
        }
        bool digits = false;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) { ++p; digits = true; }
        if (p < end && *p == '.') {
            ++p;
            while (p < end && std::isdigit(static_cast<unsigned char>(*p))) { ++p; digits = true; }
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '-' || *p == '+')) {
                ++p;
            }
            while (p < end && std::isdigit(static_cast<unsigned char>(*p))) { ++p; }
        }
        if (!digits) {
            return fail("expected a number");
        }
        out = std::strtod(std::string(start, p).c_str(), nullptr);
        return true;
    }

    bool parse_value(JValue & v, int depth) {
        if (depth > 64) {
            return fail("nesting too deep");
        }
        skip_ws();
        if (p >= end) {
            return fail("unexpected end of input");
        }
        switch (*p) {
            case '{': {
                ++p;
                v.type = JValue::OBJ;
                skip_ws();
                if (p < end && *p == '}') {
                    ++p;
                    return true;
                }
                for (;;) {
                    skip_ws();
                    std::string key;
                    if (!parse_string(key)) {
                        return false;
                    }
                    skip_ws();
                    if (p >= end || *p != ':') {
                        return fail("expected ':'");
                    }
                    ++p;
                    JValue sub;
                    if (!parse_value(sub, depth + 1)) {
                        return false;
                    }
                    v.obj.emplace_back(std::move(key), std::move(sub));
                    skip_ws();
                    if (p < end && *p == ',') {
                        ++p;
                        continue;
                    }
                    if (p < end && *p == '}') {
                        ++p;
                        return true;
                    }
                    return fail("expected ',' or '}'");
                }
            }
            case '[': {
                ++p;
                v.type = JValue::ARR;
                skip_ws();
                if (p < end && *p == ']') {
                    ++p;
                    return true;
                }
                for (;;) {
                    JValue sub;
                    if (!parse_value(sub, depth + 1)) {
                        return false;
                    }
                    v.arr.push_back(std::move(sub));
                    skip_ws();
                    if (p < end && *p == ',') {
                        ++p;
                        continue;
                    }
                    if (p < end && *p == ']') {
                        ++p;
                        return true;
                    }
                    return fail("expected ',' or ']'");
                }
            }
            case '"':
                v.type = JValue::STR;
                return parse_string(v.str);
            case 't':
                if (!literal("true")) {
                    return fail("expected 'true'");
                }
                v.type = JValue::BOOL;
                v.b    = true;
                return true;
            case 'f':
                if (!literal("false")) {
                    return fail("expected 'false'");
                }
                v.type = JValue::BOOL;
                v.b    = false;
                return true;
            case 'n':
                if (!literal("null")) {
                    return fail("expected 'null'");
                }
                v.type = JValue::NUL;
                return true;
            default:
                v.type = JValue::NUM;
                return parse_number(v.num);
        }
    }
};

bool j_string(const JValue * v, std::string & out) {
    if (v == nullptr || v->type != JValue::STR) {
        return false;
    }
    out = v->str;
    return true;
}

bool j_number(const JValue * v, double & out) {
    if (v == nullptr || v->type != JValue::NUM) {
        return false;
    }
    out = v->num;
    return true;
}

int32_t j_int(const JValue * v, int32_t fallback = 0) {
    double d = 0.0;
    if (!j_number(v, d)) {
        return fallback;
    }
    return static_cast<int32_t>(std::llround(d));
}

bool j_bool(const JValue * v, bool fallback = false) {
    if (v == nullptr || v->type != JValue::BOOL) {
        return fallback;
    }
    return v->b;
}

std::string format(const char * fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf);
}

std::string fmt_double(double v, int decimals = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    return std::string(buf);
}

// ---------------------------------------------------------------------------------------------
// profile parsing
// ---------------------------------------------------------------------------------------------

void parse_topology(const JValue & root, llama_tune_profile & p) {
    const JValue * topo = root.find("topology");
    if (topo == nullptr || topo->type != JValue::OBJ) {
        return;
    }
    p.packages         = j_int(topo->find("packages"));
    p.cores            = j_int(topo->find("cores"));
    p.threads_per_core = j_int(topo->find("threads_per_core"), 1);
    p.distance_known   = j_bool(topo->find("distance_known"));
    if (p.threads_per_core < 1) {
        p.threads_per_core = 1;
    }

    const JValue * nodes = topo->find("nodes");
    if (nodes != nullptr && nodes->type == JValue::ARR) {
        for (const JValue & n : nodes->arr) {
            if (n.type != JValue::OBJ) {
                continue;
            }
            llama_tune_profile_node node;
            node.id        = j_int(n.find("id"));
            double mem     = 0.0;
            if (j_number(n.find("mem_bytes"), mem) && mem > 0.0) {
                node.mem_bytes = static_cast<uint64_t>(mem);
            }
            const JValue * cpus = n.find("cpus");
            if (cpus != nullptr && cpus->type == JValue::ARR) {
                for (const JValue & c : cpus->arr) {
                    node.cpus.push_back(j_int(&c));
                }
            }
            p.nodes.push_back(std::move(node));
        }
    }
    p.n_nodes = static_cast<int32_t>(p.nodes.size());

    const JValue * dist = topo->find("distance");
    if (dist != nullptr && dist->type == JValue::ARR) {
        for (const JValue & row : dist->arr) {
            std::vector<int32_t> r;
            if (row.type == JValue::ARR) {
                for (const JValue & v : row.arr) {
                    r.push_back(j_int(&v));
                }
            }
            p.distance.push_back(std::move(r));
        }
    }
}

// Mean local read bandwidth (best thread count per node) and mean remote read bandwidth
// (off-diagonal cells of the all-cores matrix). Both 0 when the profile has no bw_gbs section.
void parse_bandwidth(const JValue & root, llama_tune_profile & p) {
    const JValue * bw = root.find("bw_gbs");
    if (bw == nullptr || bw->type != JValue::OBJ) {
        return;
    }
    double local_sum = 0.0;
    int    local_n   = 0;
    const JValue * local = bw->find("local");
    if (local != nullptr && local->type == JValue::ARR) {
        for (const JValue & nb : local->arr) {
            double best = 0.0;
            const JValue * results = nb.find("results");
            if (results != nullptr && results->type == JValue::ARR) {
                for (const JValue & r : results->arr) {
                    double v = 0.0;
                    if (j_number(r.find("read"), v) && v > best) {
                        best = v;
                    }
                }
            }
            if (best > 0.0) {
                local_sum += best;
                ++local_n;
            }
        }
    }
    if (local_n > 0) {
        p.bw_local_gbs = local_sum / local_n;
    }

    const JValue * matrix = bw->find("matrix");
    if (matrix != nullptr && matrix->type == JValue::ARR) {
        double remote_sum = 0.0;
        int    remote_n   = 0;
        const size_t nn = matrix->arr.size();
        for (size_t i = 0; i < nn; ++i) {
            const JValue & row = matrix->arr[i];
            if (row.type != JValue::ARR) {
                continue;
            }
            for (size_t j = 0; j < row.arr.size(); ++j) {
                double v = 0.0;
                if (i == j || !j_number(&row.arr[j], v) || v <= 0.0) {
                    continue;
                }
                remote_sum += v;
                ++remote_n;
            }
        }
        if (remote_n > 0) {
            p.bw_remote_gbs = remote_sum / remote_n;
        }
    }
}

void parse_tuning(const JValue & root, llama_tune_profile & p) {
    const JValue * tuning = root.find("tuning");
    if (tuning == nullptr || tuning->type != JValue::OBJ) {
        return;
    }
    p.has_tuning       = true;
    p.threads_per_node = j_int(tuning->find("threads_per_node"), 0);
    p.ht_tg            = j_int(tuning->find("ht_tg"), -1);
    p.ht_pp            = j_int(tuning->find("ht_pp"), -1);
    p.pp_threads_per_node = j_int(tuning->find("pp_threads_per_node"), 0);
    j_string(tuning->find("numa_mode"), p.numa_mode);
    j_string(tuning->find("barrier"),   p.barrier);
    {
        const JValue * pf = tuning->find("prefetch_bytes");
        if (pf != nullptr && pf->type == JValue::NUM) {
            p.prefetch_bytes = j_int(pf, -1);
        }
    }

    const JValue * tg = tuning->find("tg");
    if (tg != nullptr && tg->type == JValue::OBJ) {
        const JValue * points = tg->find("points");
        if (points != nullptr && points->type == JValue::ARR) {
            for (const JValue & pt : points->arr) {
                if (pt.type != JValue::OBJ) {
                    continue;
                }
                llama_tune_profile_tg_point point;
                point.node          = j_int(pt.find("node"));
                point.threads       = j_int(pt.find("threads"));
                point.columns       = j_int(pt.find("columns"), 1);
                point.ht            = j_bool(pt.find("ht"));
                point.weights_per_s = 0.0;
                point.gbs           = 0.0;
                (void) j_number(pt.find("weights_per_s"), point.weights_per_s);
                (void) j_number(pt.find("gbs"),           point.gbs);
                p.tg_points.push_back(point);
            }
        }
    }

    const JValue * why = tuning->find("why");
    if (why != nullptr && why->type == JValue::ARR) {
        for (const JValue & w : why->arr) {
            if (w.type == JValue::STR) {
                p.tuning_why.push_back(w.str);
            }
        }
    }
}

bool parse_profile(const std::string & text, llama_tune_profile & out, std::string & error) {
    JParser parser(text);
    JValue root;
    if (!parser.parse_value(root, 0)) {
        error = parser.err.empty() ? "invalid JSON" : parser.err;
        return false;
    }
    if (root.type != JValue::OBJ) {
        error = "profile is not a JSON object";
        return false;
    }

    out = llama_tune_profile();
    out.schema = j_int(root.find("schema"), 0);
    if (out.schema < 1) {
        error = "missing or invalid 'schema' field";
        return false;
    }
    j_string(root.find("tool_version"), out.tool_version);
    j_string(root.find("timestamp"),    out.timestamp);
    j_string(root.find("mode"),         out.mode);

    const JValue * host = root.find("host");
    if (host != nullptr && host->type == JValue::OBJ) {
        j_string(host->find("os"),        out.host_os);
        j_string(host->find("cpu_model"), out.cpu_model);
    }

    parse_topology(root, out);
    parse_bandwidth(root, out);
    parse_tuning(root, out);

    if (out.n_nodes < 1) {
        error = "profile has no NUMA nodes (topology.nodes is empty)";
        return false;
    }
    out.ok = true;
    return true;
}

} // namespace

double llama_tune_profile_remote_ratio(const llama_tune_profile & profile) {
    if (profile.bw_local_gbs <= 0.0 || profile.bw_remote_gbs <= 0.0) {
        return 0.0;
    }
    return profile.bw_remote_gbs / profile.bw_local_gbs;
}

bool llama_tune_profile_parse(const std::string & text, llama_tune_profile & out) {
    std::string error;
    const bool ok = parse_profile(text, out, error);
    out.ok    = ok;
    out.error = ok ? std::string() : error;
    return ok;
}

bool llama_tune_profile_load(const std::string & path, llama_tune_profile & out) {
    out = llama_tune_profile();
    out.path = path;

    std::ifstream f(path.c_str(), std::ios::binary);
    if (!f) {
        out.error = "cannot open '" + path + "'";
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    std::string error;
    const bool ok = parse_profile(text, out, error);
    out.ok    = ok;
    out.error = ok ? std::string() : error;
    out.path  = path;
    return ok;
}

// ---------------------------------------------------------------------------------------------
// policy
// ---------------------------------------------------------------------------------------------

namespace {

int clamp_threads(int32_t want, int32_t logical_cpus, std::vector<std::string> & notes) {
    if (want <= 0) {
        return -1;
    }
    if (logical_cpus > 0 && want > logical_cpus) {
        notes.push_back(format("thread count %d clamped to the %d logical CPUs of this host",
                               static_cast<int>(want), static_cast<int>(logical_cpus)));
        return logical_cpus;
    }
    return want;
}

} // namespace

llama_tune_plan llama_tune_plan_compute(const llama_tune_profile & profile, const llama_tune_user & user) {
    llama_tune_plan plan;
    plan.numa = "";
    plan.pin  = "none";

    if (!profile.ok) {
        plan.notes.push_back("machine profile: none (" + (profile.error.empty() ? std::string("not given") : profile.error) + ")");
        return plan;
    }

    const bool multi = profile.n_nodes > 1;
    plan.notes.push_back(format("machine profile: %s, schema %d, mode %s, %d node(s), %d cores, %d threads/core%s",
                                profile.path.c_str(), static_cast<int>(profile.schema), profile.mode.c_str(),
                                static_cast<int>(profile.n_nodes), static_cast<int>(profile.cores),
                                static_cast<int>(profile.threads_per_core),
                                profile.has_tuning ? ", with tuning" : ", no tuning section (schema v1)"));

    const int32_t cores_per_node = profile.n_nodes > 0 ? profile.cores / profile.n_nodes : 0;

    // --- TG threads ---------------------------------------------------------------------------
    int32_t tpn = profile.has_tuning ? profile.threads_per_node : 0;
    bool    ht_tg = profile.ht_tg > 0;
    if (tpn <= 0 && cores_per_node > 0) {
        // no tuning section (schema v1) or an unmeasured value: one thread per physical core
        tpn   = ht_tg ? 2 * cores_per_node : cores_per_node;
    }
    if (user.n_threads > 0) {
        plan.notes.push_back(format("-t %d kept (explicit flag wins over the profile)", static_cast<int>(user.n_threads)));
    } else if (tpn > 0) {
        plan.n_threads = clamp_threads(tpn * profile.n_nodes, user.logical_cpus, plan.notes);
        plan.notes.push_back(format("TG threads %d = %d per node x %d node(s), hyperthreading %s%s",
                                    static_cast<int>(plan.n_threads), static_cast<int>(tpn),
                                    static_cast<int>(profile.n_nodes), ht_tg ? "on" : "off",
                                    profile.mode == "dev" ? " (dev-mode profile: sanity numbers only, D30)" : ""));
    }

    // --- PP threads ---------------------------------------------------------------------------
    if (user.n_threads_batch > 0) {
        plan.notes.push_back(format("-tb %d kept (explicit flag wins over the profile)",
                                    static_cast<int>(user.n_threads_batch)));
    } else if (profile.has_tuning && (profile.pp_threads_per_node > 0 ||
                                      (profile.ht_pp >= 0 && (tpn > 0 || cores_per_node > 0)))) {
        // the measured 4-column winner when the profile has it (that is the comparison the ht_pp
        // decision was made from); otherwise HT doubles the TG count per node
        int32_t per_node = profile.pp_threads_per_node;
        if (per_node <= 0) {
            const int32_t base = tpn > 0 ? tpn : cores_per_node;
            per_node = profile.ht_pp > 0 ? 2 * base : base;
        }
        plan.n_threads_batch = clamp_threads(per_node * profile.n_nodes, user.logical_cpus, plan.notes);
        plan.notes.push_back(format("batch threads %d = %d per node x %d node(s), hyperthreading %s (PP measurement)",
                                    static_cast<int>(plan.n_threads_batch), static_cast<int>(per_node),
                                    static_cast<int>(profile.n_nodes), profile.ht_pp > 0 ? "on" : "off"));
    }

    // --- NUMA strategy ------------------------------------------------------------------------
    if (!multi) {
        plan.notes.push_back("single NUMA node: no NUMA strategy applied");
    } else if (user.numa_set) {
        plan.notes.push_back("--numa kept (explicit flag wins over the profile)");
    } else if (user.cpumask_set) {
        // the engine's NUMA strategies pin each thread to a whole node, which would replace the
        // user's -C/-Cr mask: an explicit affinity request wins over profile-driven pinning
        plan.notes.push_back("NUMA strategy not applied: the explicit CPU mask wins (profile pinning "
                             "would replace it); pass --numa yourself to combine both");
    } else {
        std::string mode = profile.numa_mode;
        if (mode.empty()) {
            const double ratio = llama_tune_profile_remote_ratio(profile);
            mode = (ratio > 0.0 && ratio < 0.5) ? "replicate" : "distribute";
            plan.notes.push_back(format("NUMA mode %s (no tuning section: remote/local bandwidth %.2f)",
                                        mode.c_str(), ratio));
        } else {
            const double ratio = llama_tune_profile_remote_ratio(profile);
            plan.notes.push_back(format("NUMA mode %s (profile; remote/local bandwidth %s)",
                                        mode.c_str(), ratio > 0.0 ? fmt_double(ratio).c_str() : "unknown"));
        }
        plan.numa = mode;
    }

    // --- barrier ------------------------------------------------------------------------------
    if (!multi) {
        plan.notes.push_back("barrier: single node, the flat default stays (nothing to gain)");
    } else if (user.barrier_set) {
        plan.notes.push_back("GGML_BARRIER kept (set in the environment, explicit wins)");
    } else if (!profile.barrier.empty()) {
        plan.env.push_back({ "GGML_BARRIER", profile.barrier,
                             format("threadpool barrier %s chosen by the measurement", profile.barrier.c_str()) });
        plan.notes.push_back("GGML_BARRIER=" + profile.barrier + " (flat vs hierarchical measured on this box)");
    }

    // --- MXFP4 GEMV prefetch ------------------------------------------------------------------
    if (user.prefetch_set) {
        plan.notes.push_back("GGML_MXFP4_SNB_PREFETCH kept (set in the environment, explicit wins)");
    } else if (profile.prefetch_bytes >= 0) {
        plan.env.push_back({ "GGML_MXFP4_SNB_PREFETCH", std::to_string(profile.prefetch_bytes),
                             "prefetch distance from the TG kernel sweep" });
        plan.notes.push_back(format("GGML_MXFP4_SNB_PREFETCH=%d (measured best; 0 = off)",
                                    static_cast<int>(profile.prefetch_bytes)));
    }

    // --- CPU pinning --------------------------------------------------------------------------
    if (!multi) {
        plan.pin = "none";
    } else if (user.cpumask_set) {
        plan.pin = "user cpumask";
        plan.notes.push_back("CPU pinning: the user's -C/-Cr mask wins; no per-node pinning from the profile");
    } else {
        plan.pin = "per-node";
        std::string map;
        for (const llama_tune_profile_node & n : profile.nodes) {
            if (!map.empty()) {
                map += " ";
            }
            map += format("node%d:%zu cpu(s)", static_cast<int>(n.id), n.cpus.size());
        }
        plan.notes.push_back("CPU pinning per NUMA node (thread i -> node i % n, engine pinning): " + map);
    }

    if (profile.schema > 2) {
        plan.notes.push_back(format("profile schema %d is newer than this engine (v2); unknown fields ignored",
                                    static_cast<int>(profile.schema)));
    }
    if (!profile.timestamp.empty()) {
        plan.notes.push_back("profile written " + profile.timestamp +
                             (profile.cpu_model.empty() ? std::string() : " on " + profile.cpu_model));
    }
    return plan;
}
