// Unit test for the machine-profile reader and the tuning policy (task 033).
//
// The profile is a text file the engine cannot afford to get wrong: it decides -t/-tb, the NUMA
// strategy, the threadpool barrier and the kernel prefetch distance. Everything below runs on
// committed fixture profiles (tools/snb-tune/tests/fixtures/profiles): the 4-node target shape and
// the 1-node dev shape, schema v1 (no `tuning`) and v2.
//
//   tests/test-tune-profile [fixtures-dir]
//
// Checked:
//   * v1 and v2 profiles parse; unknown fields and a newer schema are accepted
//   * the 4-node v2 profile -> replicate + hier + prefetch + threads (TG and PP), per-node pinning
//   * explicit user flags (-t/-tb, --numa, -C, GGML_BARRIER, GGML_MXFP4_SNB_PREFETCH) always win
//   * the thread counts are clamped to the host's logical CPUs
//   * a 1-node profile applies nothing NUMA-specific
//   * a profile without `tuning` still yields the NUMA strategy from the bandwidth matrix
//   * broken input fails with an error and applies nothing (never a plausible-looking wrong plan)

#include "llama-tune-profile.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } \
} while (0)

#define CHECKF(cond, ...) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
        ++g_fail; \
    } \
} while (0)

static std::string g_dir = "tools/snb-tune/tests/fixtures/profiles";

static bool load(const char * name, llama_tune_profile & p) {
    const std::string path = g_dir + "/" + name;
    if (!llama_tune_profile_load(path, p)) {
        std::printf("FAIL cannot load %s: %s\n", path.c_str(), p.error.c_str());
        ++g_fail;
        return false;
    }
    return true;
}

// Is there an env entry with this name (and, when given, this value)?
static bool has_env(const llama_tune_plan & plan, const char * name, const char * value = nullptr) {
    for (const llama_tune_env & e : plan.env) {
        if (e.name == name && (value == nullptr || e.value == value)) {
            return true;
        }
    }
    return false;
}

static bool notes_contain(const llama_tune_plan & plan, const char * needle) {
    for (const std::string & n : plan.notes) {
        if (n.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// parsing
// ---------------------------------------------------------------------------------------------

static void test_parse_target_v2() {
    llama_tune_profile p;
    if (!load("target-4node-v2.json", p)) {
        return;
    }
    CHECK(p.ok);
    CHECK(p.schema == 2);
    CHECK(p.n_nodes == 4);
    CHECK(p.cores == 32);
    CHECK(p.threads_per_core == 2);
    CHECK(p.has_tuning);
    CHECK(p.threads_per_node == 8);
    CHECK(p.ht_tg == 0);
    CHECK(p.ht_pp == 1);
    CHECK(p.pp_threads_per_node == 16);
    CHECK(p.numa_mode == "replicate");
    CHECK(p.barrier == "hier");
    CHECK(p.prefetch_bytes == 1024);
    CHECK(p.tg_points.size() > 0);
    CHECK(!p.nodes.empty() && p.nodes[0].mem_bytes == 274877906944ull);
    CHECK(!p.nodes.empty() && p.nodes[0].cpus.size() == 16);
    CHECK(std::fabs(llama_tune_profile_remote_ratio(p) - 0.18) < 0.08);
    std::printf("parse: target-4node-v2: %d nodes, %d cores, tpn=%d, numa=%s, barrier=%s, prefetch=%d\n",
                (int) p.n_nodes, (int) p.cores, (int) p.threads_per_node, p.numa_mode.c_str(),
                p.barrier.c_str(), (int) p.prefetch_bytes);
}

static void test_parse_v1_and_forward_compat() {
    llama_tune_profile p;
    if (load("target-4node-v1.json", p)) {
        CHECK(p.ok);
        CHECK(p.schema == 1);
        CHECK(p.n_nodes == 4);
        CHECK(!p.has_tuning);
        CHECK(p.threads_per_node == 0);
        CHECK(p.numa_mode.empty());
        CHECK(p.prefetch_bytes == -1);
        std::printf("parse: target-4node-v1: schema %d, no tuning, remote ratio %.2f\n",
                    (int) p.schema, llama_tune_profile_remote_ratio(p));
    }

    // A newer schema plus an unknown field must still load (readers ignore what they do not know).
    const std::string path = g_dir + "/target-4node-v2.json";
    llama_tune_profile base;
    if (!load("target-4node-v2.json", base)) {
        return;
    }
    (void) path;
    std::string text;
    {
        // read the fixture, then patch two fields with plain text edits
        FILE * f = std::fopen((g_dir + "/target-4node-v2.json").c_str(), "rb");
        if (f == nullptr) {
            std::printf("FAIL cannot reopen the v2 fixture\n");
            ++g_fail;
            return;
        }
        char buf[4096];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
            text.append(buf, n);
        }
        std::fclose(f);
    }
    const size_t pos = text.find("\"schema\": 2");
    if (pos == std::string::npos) {
        std::printf("FAIL v2 fixture has no \"schema\": 2\n");
        ++g_fail;
        return;
    }
    text.replace(pos, std::string("\"schema\": 2").size(), "\"schema\": 3, \"future_field\": [1, 2, 3]");
    llama_tune_profile future;
    CHECK(llama_tune_profile_parse(text, future));
    CHECK(future.schema == 3);
    CHECK(future.has_tuning);
    CHECK(future.threads_per_node == 8);
    std::printf("parse: schema 3 with an unknown field loads (threads_per_node=%d)\n",
                (int) future.threads_per_node);
}

static void test_parse_errors() {
    llama_tune_profile p;
    CHECK(!llama_tune_profile_load(g_dir + "/does-not-exist.json", p));
    CHECK(!p.ok);
    CHECK(!p.error.empty());

    CHECK(!llama_tune_profile_parse("{ this is not json", p));
    CHECK(!p.ok);

    CHECK(!llama_tune_profile_parse("{\"schema\": 2, \"topology\": {\"nodes\": []}}", p));
    CHECK(!p.ok);
    CHECK(p.error.find("nodes") != std::string::npos);
    std::printf("parse: broken input rejected with an error (\"%s\")\n", p.error.c_str());
}

// ---------------------------------------------------------------------------------------------
// policy: target 4-node profile
// ---------------------------------------------------------------------------------------------

static void test_target_v2_plan() {
    llama_tune_profile p;
    if (!load("target-4node-v2.json", p)) {
        return;
    }

    // 1. no user flags: everything comes from the profile
    llama_tune_user user;
    user.logical_cpus = 64;
    llama_tune_plan plan = llama_tune_plan_compute(p, user);
    CHECKF(plan.n_threads == 32, "TG threads %d, expected 8/thread per node x 4", (int) plan.n_threads);
    CHECKF(plan.n_threads_batch == 64, "PP threads %d, expected 16/node x 4 (HT on for PP)", (int) plan.n_threads_batch);
    CHECK(plan.numa == "replicate");
    CHECK(has_env(plan, "GGML_BARRIER", "hier"));
    CHECK(has_env(plan, "GGML_MXFP4_SNB_PREFETCH", "1024"));
    CHECK(plan.pin == "per-node");
    CHECK(notes_contain(plan, "TG threads 32"));
    CHECK(notes_contain(plan, "batch threads 64"));
    std::printf("plan: target v2 -> -t %d -tb %d numa %s pin %s (%zu env, %zu notes)\n",
                (int) plan.n_threads, (int) plan.n_threads_batch, plan.numa.c_str(), plan.pin.c_str(),
                plan.env.size(), plan.notes.size());

    // 2. explicit -t/-tb win
    llama_tune_user u2;
    u2.n_threads = 7;
    u2.n_threads_batch = 9;
    u2.logical_cpus = 64;
    plan = llama_tune_plan_compute(p, u2);
    CHECK(plan.n_threads == -1);
    CHECK(plan.n_threads_batch == -1);
    CHECK(plan.numa == "replicate");   // the rest still applies
    CHECK(notes_contain(plan, "explicit flag wins"));

    // 3. explicit --numa wins
    llama_tune_user u3;
    u3.numa_set = true;
    u3.logical_cpus = 64;
    plan = llama_tune_plan_compute(p, u3);
    CHECK(plan.numa.empty());
    CHECK(plan.n_threads == 32);
    CHECK(has_env(plan, "GGML_BARRIER", "hier"));

    // 4. GGML_BARRIER / prefetch already in the environment win, and so does a user cpumask
    //    (the engine's NUMA strategies pin a thread to a whole node, which would replace the mask)
    llama_tune_user u4;
    u4.barrier_set = true;
    u4.prefetch_set = true;
    u4.cpumask_set = true;
    u4.logical_cpus = 64;
    plan = llama_tune_plan_compute(p, u4);
    CHECK(!has_env(plan, "GGML_BARRIER"));
    CHECK(!has_env(plan, "GGML_MXFP4_SNB_PREFETCH"));
    CHECK(plan.pin == "user cpumask");
    CHECK(plan.numa.empty());
    CHECK(notes_contain(plan, "explicit CPU mask wins"));

    // 4b. ... unless the user also asked for --numa explicitly
    llama_tune_user u4b = u4;
    u4b.numa_set = true;
    plan = llama_tune_plan_compute(p, u4b);
    CHECK(plan.numa.empty());          // explicit --numa wins over the profile: leave it alone
    CHECK(notes_contain(plan, "--numa kept"));

    // 5. clamping to this host's logical CPUs
    llama_tune_user u5;
    u5.logical_cpus = 16;
    plan = llama_tune_plan_compute(p, u5);
    CHECKF(plan.n_threads == 16, "%d", (int) plan.n_threads);
    CHECKF(plan.n_threads_batch == 16, "%d", (int) plan.n_threads_batch);
    CHECK(notes_contain(plan, "clamped"));
}

static void test_target_v1_plan() {
    llama_tune_profile p;
    if (!load("target-4node-v1.json", p)) {
        return;
    }
    llama_tune_user user;
    user.logical_cpus = 64;
    const llama_tune_plan plan = llama_tune_plan_compute(p, user);
    // no tuning section: one thread per physical core, and the NUMA mode from the bandwidth matrix
    CHECKF(plan.n_threads == 32, "TG threads %d, expected 32", (int) plan.n_threads);
    CHECK(plan.n_threads_batch == -1);
    CHECK(plan.numa == "replicate");
    CHECK(!has_env(plan, "GGML_BARRIER"));
    CHECK(!has_env(plan, "GGML_MXFP4_SNB_PREFETCH"));
    CHECK(plan.pin == "per-node");
    std::printf("plan: target v1 -> -t %d, numa %s, no barrier/prefetch env\n",
                (int) plan.n_threads, plan.numa.c_str());
}

// ---------------------------------------------------------------------------------------------
// policy: single-node profiles
// ---------------------------------------------------------------------------------------------

static void test_single_node_plans() {
    llama_tune_profile p1;
    if (load("single-1node-v1.json", p1)) {
        llama_tune_user user;
        user.logical_cpus = 8;
        const llama_tune_plan plan = llama_tune_plan_compute(p1, user);
        CHECK(plan.n_threads == 4);         // one thread per physical core
        CHECK(plan.n_threads_batch == -1);
        CHECK(plan.numa.empty());           // nothing NUMA-specific on one node
        CHECK(plan.pin == "none");
        CHECK(plan.env.empty());
        CHECK(notes_contain(plan, "single NUMA node"));
        std::printf("plan: single-1node-v1 -> -t %d, nothing NUMA-specific\n", (int) plan.n_threads);
    }

    llama_tune_profile p2;
    if (load("single-1node-v2.json", p2)) {
        llama_tune_user user;
        user.logical_cpus = 12;
        const llama_tune_plan plan = llama_tune_plan_compute(p2, user);
        CHECK(plan.n_threads == 2);         // the dev profile was measured with --max-threads 2
        CHECK(plan.n_threads_batch == 2);   // pp_threads_per_node = 2 in that profile
        CHECK(plan.numa.empty());
        CHECK(!has_env(plan, "GGML_BARRIER"));   // flat is the default on one node
        CHECK(has_env(plan, "GGML_MXFP4_SNB_PREFETCH", "1024"));
        CHECK(plan.pin == "none");
        CHECK(notes_contain(plan, "dev-mode profile"));
        std::printf("plan: single-1node-v2 -> -t %d -tb %d, prefetch %s\n", (int) plan.n_threads,
                    (int) plan.n_threads_batch, plan.env.empty() ? "-" : plan.env[0].value.c_str());
    }

    // A profile that failed to load must not produce any setting at all.
    llama_tune_profile broken;
    CHECK(!llama_tune_profile_load(g_dir + "/does-not-exist.json", broken));
    llama_tune_user user;
    user.logical_cpus = 8;
    const llama_tune_plan plan = llama_tune_plan_compute(broken, user);
    CHECK(plan.n_threads == -1);
    CHECK(plan.n_threads_batch == -1);
    CHECK(plan.numa.empty());
    CHECK(plan.env.empty());
}

// ---------------------------------------------------------------------------------------------
// determinism
// ---------------------------------------------------------------------------------------------

static void test_deterministic() {
    llama_tune_profile p;
    if (!load("target-4node-v2.json", p)) {
        return;
    }
    llama_tune_user user;
    user.logical_cpus = 64;
    const llama_tune_plan a = llama_tune_plan_compute(p, user);
    const llama_tune_plan b = llama_tune_plan_compute(p, user);
    CHECK(a.n_threads == b.n_threads);
    CHECK(a.n_threads_batch == b.n_threads_batch);
    CHECK(a.numa == b.numa);
    CHECK(a.notes == b.notes);
    CHECK(a.env.size() == b.env.size());
    for (size_t i = 0; i < a.env.size() && i < b.env.size(); ++i) {
        CHECK(a.env[i].name == b.env[i].name);
        CHECK(a.env[i].value == b.env[i].value);
    }
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        g_dir = argv[1];
    }
    std::printf("test-tune-profile: fixtures %s\n", g_dir.c_str());

    test_parse_target_v2();
    test_parse_v1_and_forward_compat();
    test_parse_errors();
    test_target_v2_plan();
    test_target_v1_plan();
    test_single_node_plans();
    test_deterministic();

    if (g_fail != 0) {
        std::printf("FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("OK: tune profile reader + policy\n");
    return 0;
}
