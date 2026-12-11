#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdint>

namespace snbtune {

void JsonWriter::newline(void) {
    buf_ += '\n';
    buf_.append(stack_.size() * 2, ' ');
}

void JsonWriter::before_value(void) {
    if (pending_key_) {
        pending_key_ = false;
        return;
    }
    if (stack_.empty()) {
        return;
    }
    Level & lvl = stack_.back();
    if (!lvl.first) {
        buf_ += ',';
    }
    lvl.first = false;
    newline();
}

void JsonWriter::begin_object(void) {
    before_value();
    buf_ += '{';
    stack_.push_back({true, true});
}

void JsonWriter::end_object(void) {
    if (!stack_.empty()) {
        const bool empty = stack_.back().first;
        stack_.pop_back();
        if (!empty) {
            newline();
        }
    }
    buf_ += '}';
}

void JsonWriter::begin_array(void) {
    before_value();
    buf_ += '[';
    stack_.push_back({false, true});
}

void JsonWriter::end_array(void) {
    if (!stack_.empty()) {
        const bool empty = stack_.back().first;
        stack_.pop_back();
        if (!empty) {
            newline();
        }
    }
    buf_ += ']';
}

void JsonWriter::key(const std::string & k) {
    if (!stack_.empty()) {
        Level & lvl = stack_.back();
        if (!lvl.first) {
            buf_ += ',';
        }
        lvl.first = false;
    }
    newline();
    write_quoted(k);
    buf_ += ": ";
    pending_key_ = true;
}

void JsonWriter::value_string(const std::string & v) {
    before_value();
    write_quoted(v);
}

void JsonWriter::value_null(void) {
    before_value();
    buf_ += "null";
}

void JsonWriter::value_bool(bool b) {
    before_value();
    buf_ += b ? "true" : "false";
}

void JsonWriter::value_int(long long v) {
    before_value();
    char tmp[32];
    std::snprintf(tmp, sizeof(tmp), "%lld", v);
    buf_ += tmp;
}

void JsonWriter::value_uint(unsigned long long v) {
    before_value();
    char tmp[32];
    std::snprintf(tmp, sizeof(tmp), "%llu", v);
    buf_ += tmp;
}

void JsonWriter::value_double(double v) {
    before_value();
    if (!std::isfinite(v)) {
        buf_ += "null";
        return;
    }
    char tmp[64];
    std::snprintf(tmp, sizeof(tmp), "%.6g", v);
    buf_ += tmp;
}

void JsonWriter::write_quoted(const std::string & s) {
    buf_ += '"';
    for (const unsigned char c : s) {
        switch (c) {
            case '"':  buf_ += "\\\""; break;
            case '\\': buf_ += "\\\\"; break;
            case '\b': buf_ += "\\b";  break;
            case '\f': buf_ += "\\f";  break;
            case '\n': buf_ += "\\n";  break;
            case '\r': buf_ += "\\r";  break;
            case '\t': buf_ += "\\t";  break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                    buf_ += esc;
                } else {
                    buf_ += static_cast<char>(c);
                }
                break;
        }
    }
    buf_ += '"';
}

}  // namespace snbtune
