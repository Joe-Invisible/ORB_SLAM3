#include "ViewerServer.h"

#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>

#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace project_remote_viewer {

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;

namespace {

struct Message {
    std::shared_ptr<const std::string> payload;
    bool binary = false;
};

struct PageFile {
    const char* name;
    const char* contentType;
};

// Maps a request path to one of the page files. Anything else is refused,
// so no other file under the web root, or outside it, can be read.
bool FindPageFile(beast::string_view target, PageFile& file) {
    if (target == "/" || target == "/index.html") {
        file = {"index.html", "text/html; charset=utf-8"};
        return true;
    }
    if (target == "/viewer.js") {
        file = {"viewer.js", "text/javascript; charset=utf-8"};
        return true;
    }
    if (target == "/viewer.css") {
        file = {"viewer.css", "text/css; charset=utf-8"};
        return true;
    }
    return false;
}

bool ReadFile(const std::string& path, std::string& contents) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    contents = buffer.str();
    return true;
}

}  // namespace

class WebSocketSession;

// Everything the network thread owns. Only that thread touches the sessions
// and the latest messages; other threads reach them through net::post.
struct ServerState {
    net::io_context io;
    tcp::acceptor acceptor{io};
    std::string webRoot;
    std::set<std::shared_ptr<WebSocketSession>> sessions;
    std::array<Message, kChannelCount> latest;
    std::atomic<std::size_t> clientCount{0};
};

// One connected page. Writes one message at a time; while a write is in
// flight, newer messages replace older unsent ones of the same channel.
class WebSocketSession : public std::enable_shared_from_this<WebSocketSession> {
public:
    WebSocketSession(tcp::socket&& socket, ServerState& state)
        : ws_(std::move(socket)), state_(state) {}

    void accept(http::request<http::string_body> request) {
        // The HTTP session's timer would otherwise close the socket.
        beast::get_lowest_layer(ws_).expires_never();

        // Pings detect a device that left without closing, such as a
        // tablet whose screen locked.
        websocket::stream_base::timeout timeouts =
            websocket::stream_base::timeout::suggested(beast::role_type::server);
        timeouts.idle_timeout = std::chrono::seconds(10);
        timeouts.keep_alive_pings = true;
        ws_.set_option(timeouts);

        ws_.async_accept(request, beast::bind_front_handler(
            &WebSocketSession::onAccept, shared_from_this()));
    }

    void offer(Channel channel, const Message& message) {
        if (!open_) {
            return;
        }
        pending_[static_cast<std::size_t>(channel)] = message;
        if (!writing_) {
            writeNext();
        }
    }

    void close() {
        if (!open_) {
            return;
        }
        open_ = false;
        beast::error_code ignored;
        beast::get_lowest_layer(ws_).socket().shutdown(tcp::socket::shutdown_both, ignored);
    }

private:
    void onAccept(beast::error_code error) {
        if (error) {
            return;
        }
        open_ = true;
        state_.sessions.insert(shared_from_this());
        state_.clientCount = state_.sessions.size();

        // A page that connects mid-run gets the current map and frames at once.
        for (std::size_t channel = 0; channel < kChannelCount; ++channel) {
            if (state_.latest[channel].payload) {
                pending_[channel] = state_.latest[channel];
            }
        }
        writeNext();
        readNext();
    }

    // The page sends nothing, but reading processes close and ping frames.
    void readNext() {
        ws_.async_read(readBuffer_, beast::bind_front_handler(
            &WebSocketSession::onRead, shared_from_this()));
    }

    void onRead(beast::error_code error, std::size_t) {
        if (error) {
            finish();
            return;
        }
        readBuffer_.consume(readBuffer_.size());
        readNext();
    }

    // Sends the next pending message, taking channels in turn so a busy
    // channel such as Frame cannot starve the map.
    void writeNext() {
        for (std::size_t step = 0; step < kChannelCount; ++step) {
            const std::size_t channel = (nextChannel_ + step) % kChannelCount;
            if (!pending_[channel].payload) {
                continue;
            }
            inFlight_ = std::move(pending_[channel]);
            pending_[channel] = Message();
            nextChannel_ = (channel + 1) % kChannelCount;

            writing_ = true;
            ws_.binary(inFlight_.binary);
            ws_.async_write(net::buffer(*inFlight_.payload), beast::bind_front_handler(
                &WebSocketSession::onWrite, shared_from_this()));
            return;
        }
        writing_ = false;
    }

    void onWrite(beast::error_code error, std::size_t) {
        inFlight_ = Message();
        if (error) {
            writing_ = false;
            finish();
            return;
        }
        if (open_) {
            writeNext();
        } else {
            writing_ = false;
        }
    }

    void finish() {
        open_ = false;
        state_.sessions.erase(shared_from_this());
        state_.clientCount = state_.sessions.size();
    }

    websocket::stream<beast::tcp_stream> ws_;
    ServerState& state_;
    beast::flat_buffer readBuffer_;
    std::array<Message, kChannelCount> pending_;
    Message inFlight_;
    std::size_t nextChannel_ = 0;
    bool writing_ = false;
    bool open_ = false;
};

namespace {

// Reads HTTP requests on one connection. Serves the page files, or hands the
// connection to a WebSocketSession when the page opens /stream.
class HttpSession : public std::enable_shared_from_this<HttpSession> {
public:
    HttpSession(tcp::socket&& socket, ServerState& state)
        : stream_(std::move(socket)), state_(state) {}

    void start() {
        readRequest();
    }

private:
    void readRequest() {
        request_ = {};
        stream_.expires_after(std::chrono::seconds(30));
        http::async_read(stream_, buffer_, request_, beast::bind_front_handler(
            &HttpSession::onRead, shared_from_this()));
    }

    void onRead(beast::error_code error, std::size_t) {
        if (error) {
            closeConnection();
            return;
        }

        if (websocket::is_upgrade(request_)) {
            if (request_.target() == "/stream") {
                std::make_shared<WebSocketSession>(stream_.release_socket(), state_)
                    ->accept(std::move(request_));
                return;
            }
            closeConnection();
            return;
        }

        sendResponse(makeResponse());
    }

    std::shared_ptr<http::response<http::string_body>> makeResponse() const {
        auto response = std::make_shared<http::response<http::string_body>>();
        response->version(request_.version());
        response->keep_alive(request_.keep_alive());
        response->set(http::field::cache_control, "no-store");

        PageFile file;
        std::string body;
        if (request_.method() != http::verb::get) {
            response->result(http::status::method_not_allowed);
            body = "Only GET is supported\n";
            response->set(http::field::content_type, "text/plain");
        } else if (!FindPageFile(request_.target(), file)) {
            response->result(http::status::not_found);
            body = "Not found\n";
            response->set(http::field::content_type, "text/plain");
        } else if (!ReadFile(state_.webRoot + "/" + file.name, body)) {
            response->result(http::status::internal_server_error);
            body = "Cannot read " + std::string(file.name) + " from the web root\n";
            response->set(http::field::content_type, "text/plain");
        } else {
            response->result(http::status::ok);
            response->set(http::field::content_type, file.contentType);
        }

        response->body() = std::move(body);
        response->prepare_payload();
        return response;
    }

    void sendResponse(std::shared_ptr<http::response<http::string_body>> response) {
        // The handler holds the response until the write completes.
        http::async_write(stream_, *response,
            [self = shared_from_this(), response](beast::error_code error, std::size_t) {
                if (error || response->need_eof()) {
                    self->closeConnection();
                    return;
                }
                self->readRequest();
            });
    }

    void closeConnection() {
        beast::error_code ignored;
        stream_.socket().shutdown(tcp::socket::shutdown_send, ignored);
    }

    beast::tcp_stream stream_;
    ServerState& state_;
    beast::flat_buffer buffer_;
    http::request<http::string_body> request_;
};

void AcceptNext(ServerState& state) {
    state.acceptor.async_accept([&state](beast::error_code error, tcp::socket socket) {
        if (error == net::error::operation_aborted) {
            return;
        }
        if (!error) {
            std::make_shared<HttpSession>(std::move(socket), state)->start();
        }
        AcceptNext(state);
    });
}

}  // namespace

ViewerServer::ViewerServer(ServerOptions options)
    : options_(std::move(options)) {}

ViewerServer::~ViewerServer() {
    stop();
}

void ViewerServer::start() {
    if (state_) {
        throw std::logic_error("ViewerServer already started");
    }
    auto state = std::make_shared<ServerState>();
    state->webRoot = options_.webRoot;

    try {
        const tcp::endpoint endpoint(net::ip::make_address(options_.address), options_.port);
        state->acceptor.open(endpoint.protocol());
        state->acceptor.set_option(net::socket_base::reuse_address(true));
        state->acceptor.bind(endpoint);
        state->acceptor.listen(net::socket_base::max_listen_connections);
    } catch (const boost::system::system_error& error) {
        throw std::runtime_error("Remote viewer cannot listen on " + options_.address + ":" +
                                 std::to_string(options_.port) + ": " + error.code().message());
    }

    boundPort_ = state->acceptor.local_endpoint().port();
    AcceptNext(*state);
    state_ = state;
    thread_ = std::thread([state]() {
        state->io.run();
    });
}

void ViewerServer::stop() {
    if (!state_) {
        return;
    }
    std::shared_ptr<ServerState> state = state_;

    // Close the sockets on the network thread, which owns them, then let the
    // remaining handlers finish with errors.
    net::post(state->io, [state]() {
        beast::error_code ignored;
        state->acceptor.close(ignored);
        const auto sessions = state->sessions;
        for (const auto& session : sessions) {
            session->close();
        }
        state->sessions.clear();
        state->clientCount = 0;
    });

    // Give connections a moment to close, then stop whatever is left, such as
    // a page download in progress.
    std::thread stopper([state]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        state->io.stop();
    });
    thread_.join();
    stopper.join();

    // Handlers still queued hold the sessions; dropping them here, after the
    // network thread has finished, closes the remaining sockets.
    state_.reset();
}

unsigned short ViewerServer::port() const {
    return state_ ? boundPort_ : options_.port;
}

std::size_t ViewerServer::clientCount() const {
    return state_ ? state_->clientCount.load() : 0;
}

void ViewerServer::publish(Channel channel, std::shared_ptr<const std::string> payload, bool binary) {
    if (!state_ || !payload) {
        return;
    }
    Message message;
    message.payload = std::move(payload);
    message.binary = binary;

    std::shared_ptr<ServerState> state = state_;
    net::post(state->io, [state, channel, message]() {
        state->latest[static_cast<std::size_t>(channel)] = message;
        for (const auto& session : state->sessions) {
            session->offer(channel, message);
        }
    });
}

}  // namespace project_remote_viewer
