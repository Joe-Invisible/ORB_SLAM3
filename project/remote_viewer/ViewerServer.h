#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <thread>

namespace project_remote_viewer {

// The kinds of message a viewer page receives. A client that falls behind
// keeps only the newest unsent message of each channel, so a slow device
// skips stale frames instead of queueing them.
enum class Channel {
    Status = 0,
    Frame,
    Preview,
    Map,
};
constexpr std::size_t kChannelCount = 4;

struct ServerOptions {
    // 0.0.0.0 accepts connections from other devices on the network.
    std::string address = "0.0.0.0";
    // 0 lets the system choose a free port; port() reports it after start().
    unsigned short port = 8080;
    // Directory holding index.html, viewer.js and viewer.css. Files are read
    // on each request, so a page edit only needs a browser reload.
    std::string webRoot;
};

// Network-thread state, defined in ViewerServer.cc.
struct ServerState;

// Serves the viewer page over HTTP and streams messages to every page that
// connects to the WebSocket at /stream. Only the three page files are served.
//
// Networking runs on one internal thread. publish(), port() and clientCount()
// may be called from any thread between start() and stop(); publish() never
// blocks on the network.
class ViewerServer {
public:
    explicit ViewerServer(ServerOptions options);
    ~ViewerServer();

    ViewerServer(const ViewerServer&) = delete;
    ViewerServer& operator=(const ViewerServer&) = delete;

    // Binds the port and starts the network thread. Throws std::runtime_error
    // if the address cannot be bound, for example when the port is in use.
    void start();
    // Closes all connections and joins the network thread. Idempotent.
    void stop();

    unsigned short port() const;
    std::size_t clientCount() const;

    // Sends the message to every connected page. The newest message of each
    // channel is also kept and sent to pages that connect later.
    void publish(Channel channel, std::shared_ptr<const std::string> payload, bool binary);

private:
    ServerOptions options_;
    std::shared_ptr<ServerState> state_;
    std::thread thread_;
    unsigned short boundPort_ = 0;
};

}  // namespace project_remote_viewer
