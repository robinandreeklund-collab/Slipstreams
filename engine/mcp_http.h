// A synchronous, loopback-only MCP Streamable HTTP client.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")
#include "json.h"
#include <chrono>
#include <stdexcept>
#include <string>

namespace slip_mcp {
struct Http {
    explicit Http(int port) {
        if (port < 1 || port > 65535) fail("invalid MCP port");
        session.value = WinHttpOpen(L"Slipstream MCP", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                    WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!session.value || !WinHttpSetTimeouts(session.value, 2000, 2000, 5000, 30000))
            fail("MCP HTTP setup failed");
        connection.value = WinHttpConnect(session.value, L"127.0.0.1", (INTERNET_PORT)port, 0);
        if (!connection.value) fail("MCP HTTP connection failed");
    }

    Http(const Http &) = delete;
    Http &operator=(const Http &) = delete;

    ~Http() {
        if (!session_id.empty()) {
            try {
                Handle request;
                open(request, L"DELETE", "", true);
            } catch (...) {}
        }
    }

    std::string post(const std::string &body, int id) {
        Handle request;
        DWORD status = open(request, L"POST", body, false);
        if (status < 200 || status >= 300) fail("MCP HTTP status error");
        if (id == 1) {
            std::wstring new_session = header(request.value, WINHTTP_QUERY_CUSTOM, L"Mcp-Session-Id");
            for (wchar_t c : new_session)
                if (c < 0x21 || c > 0x7e) fail("invalid MCP session ID");
            session_id = std::move(new_session);
            initialized = true;
        }
        if (id == 0 && status == 202) return {};
        if (status != 200) fail("unexpected MCP HTTP status");

        std::wstring type = header(request.value, WINHTTP_QUERY_CONTENT_TYPE);
        type = type.substr(0, type.find(L';'));
        while (!type.empty() && (type.back() == L' ' || type.back() == L'\t')) type.pop_back();
        for (wchar_t &c : type) if (c >= L'A' && c <= L'Z') c += L'a' - L'A';
        const bool sse = type == L"text/event-stream";
        if (!sse && type != L"application/json") fail("unexpected MCP content type");

        std::string response, line, event;
        bool skip_lf = false;
        size_t total = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (;;) {
            if (std::chrono::steady_clock::now() >= deadline) fail("MCP HTTP timeout");
            DWORD available = 0;
            if (!WinHttpQueryDataAvailable(request.value, &available)) fail("MCP HTTP read failed");
            if (!available) break;
            if (total == limit) fail("MCP response too large");
            char buf[8192];
            DWORD count = available < sizeof buf ? available : (DWORD)sizeof buf;
            if (count > limit - total) count = (DWORD)(limit - total);
            DWORD read = 0;
            if (!WinHttpReadData(request.value, buf, count, &read)) fail("MCP HTTP read failed");
            if (!read) break;
            total += read;
            if (!sse) {
                response.append(buf, read);
                continue;
            }

            // SSE dispatches an event on a blank line, with all data fields joined by LF.
            for (DWORD i = 0; i < read; ++i) {
                const char c = buf[i];
                if (skip_lf && c == '\n') { skip_lf = false; continue; }
                skip_lf = c == '\r';
                if (c != '\r' && c != '\n') { line += c; continue; }
                if (line.empty()) {
                    if (!event.empty()) {
                        event.pop_back();
                        if (matches(event, id)) return event;
                        event.clear();
                    }
                } else if (line == "data" || line.compare(0, 5, "data:") == 0) {
                    size_t start = line.size() == 4 ? 4 : 5;
                    if (start < line.size() && line[start] == ' ') ++start;
                    event.append(line, start, std::string::npos);
                    event += '\n';
                }
                line.clear();
            }
        }
        if (sse) fail("MCP event stream ended");
        return response;
    }

private:
    static constexpr size_t limit = 1024 * 1024;
    struct Handle {
        HINTERNET value = nullptr;
        ~Handle() { if (value) WinHttpCloseHandle(value); }
        Handle() = default;
        Handle(const Handle &) = delete;
        Handle &operator=(const Handle &) = delete;
    };
    Handle session, connection;
    std::wstring session_id;
    bool initialized = false;

    [[noreturn]] static void fail(const char *message) { throw std::runtime_error(message); }

    static std::wstring header(HINTERNET request, DWORD query, LPCWSTR name = WINHTTP_HEADER_NAME_BY_INDEX) {
        DWORD bytes = 0;
        if (!WinHttpQueryHeaders(request, query, name, nullptr, &bytes, WINHTTP_NO_HEADER_INDEX)) {
            const DWORD err = GetLastError();
            if (err == ERROR_WINHTTP_HEADER_NOT_FOUND) return {};
            if (err != ERROR_INSUFFICIENT_BUFFER || bytes > limit) fail("MCP HTTP header error");
        }
        std::wstring value(bytes / sizeof(wchar_t), L'\0');
        if (!WinHttpQueryHeaders(request, query, name, value.data(), &bytes, WINHTTP_NO_HEADER_INDEX))
            fail("MCP HTTP header error");
        value.resize(bytes / sizeof(wchar_t));
        return value;
    }

    DWORD open(Handle &request, LPCWSTR method, const std::string &body, bool cleanup) {
        if (body.size() > limit) fail("MCP request too large");
        request.value = WinHttpOpenRequest(connection.value, method, L"/mcp", nullptr,
                                           WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
        if (!request.value) fail("MCP HTTP request failed");
        DWORD disable = WINHTTP_DISABLE_REDIRECTS | WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_AUTHENTICATION;
        if (!WinHttpSetOption(request.value, WINHTTP_OPTION_DISABLE_FEATURE, &disable, sizeof disable))
            fail("MCP HTTP setup failed");
        if (cleanup && !WinHttpSetTimeouts(request.value, 1000, 1000, 1000, 1000))
            fail("MCP HTTP setup failed");

        std::wstring headers = L"Accept: application/json, text/event-stream\r\n";
        if (!cleanup) headers += L"Content-Type: application/json\r\n";
        if (initialized) headers += L"MCP-Protocol-Version: 2025-06-18\r\n";
        if (!session_id.empty()) headers += L"Mcp-Session-Id: " + session_id + L"\r\n";
        const DWORD size = (DWORD)body.size();
        if (!WinHttpSendRequest(request.value, headers.c_str(), (DWORD)headers.size(),
                                size ? const_cast<char *>(body.data()) : WINHTTP_NO_REQUEST_DATA, size, size, 0) ||
            !WinHttpReceiveResponse(request.value, nullptr))
            fail("MCP HTTP request failed");
        DWORD status = 0, bytes = sizeof status;
        if (!WinHttpQueryHeaders(request.value, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                 WINHTTP_HEADER_NAME_BY_INDEX, &status, &bytes, WINHTTP_NO_HEADER_INDEX))
            fail("MCP HTTP status error");
        return status;
    }

    static bool matches(const std::string &event, int id) {
        if (event.empty()) return false;
        if (!JStrict::whole(event)) fail("invalid MCP event JSON");
        JParse parser{event.data(), event.data() + event.size()};
        const JVal value = parser.val();
        if (!parser.ok || value.t != JVal::Obj) fail("invalid MCP event JSON");
        const JVal *response_id = value.get("id");
        return response_id && response_id->t == JVal::Num && response_id->n == id &&
               (value.has("result") || value.has("error"));
    }
};
}
