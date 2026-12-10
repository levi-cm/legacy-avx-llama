// Minimal dependency-free JSON writer (pretty printed, stable key order).
#pragma once

#include <string>
#include <vector>

namespace snbtune {

class JsonWriter {
public:
    void begin_object(void);
    void end_object(void);
    void begin_array(void);
    void end_array(void);

    void key(const std::string & k);

    void value_string(const std::string & v);
    void value_null(void);
    void value_bool(bool b);
    void value_int(long long v);
    void value_uint(unsigned long long v);
    void value_double(double v);

    // Convenience: "key": value.
    void member_string(const std::string & k, const std::string & v) { key(k); value_string(v); }
    void member_int(const std::string & k, long long v)            { key(k); value_int(v); }
    void member_uint(const std::string & k, unsigned long long v)  { key(k); value_uint(v); }
    void member_bool(const std::string & k, bool v)                { key(k); value_bool(v); }
    void member_double(const std::string & k, double v)            { key(k); value_double(v); }
    void member_null(const std::string & k)                        { key(k); value_null(); }

    const std::string & text(void) const { return buf_; }

private:
    struct Level {
        bool is_object;
        bool first;
    };

    void before_value(void);
    void newline(void);
    void write_quoted(const std::string & s);

    std::string buf_;
    std::vector<Level> stack_;
    bool pending_key_ = false;
};

}  // namespace snbtune
