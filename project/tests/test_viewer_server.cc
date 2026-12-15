#include "project/remote_viewer/ViewerMessages.h"
#include "project/remote_viewer/ViewerServer.h"

#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>

#include <opencv2/core.hpp>

#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

using project_remote_viewer::Channel;
using project_remote_viewer::EncodeJpeg;
using project_remote_viewer::EncodeMap;
using project_remote_viewer::EncodeStatus;
using project_remote_viewer::MapSnapshot;
using project_remote_viewer::ServerOptions;
using project_remote_viewer::StatusSnapshot;
using project_remote_viewer::ViewerServer;

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Operation>
void RequireThrows(Operation operation, const std::string& message) {
    bool thrown = false;
    try {
        operation();
    } catch (const std::exception&) {
        thrown = true;
    }
    Require(thrown, message);
}

std::shared_ptr<const std::string> Share(const std::string& text) {
    return std::make_shared<const std::string>(text);
}

ServerOptions LocalOptions(unsigned short port = 0) {
    ServerOptions options;
    options.address = "127.0.0.1";
    options.port = port;
    options.webRoot = ORB_REMOTE_VIEWER_WEB_ROOT;
    return options;
}

http::response<http::string_body> Get(unsigned short port, const std::string& target) {
    net::io_context io;
    beast::tcp_stream stream(io);
    stream.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), port));

    http::request<http::empty_body> request(http::verb::get, target, 11);
    request.set(http::field::host, "localhost");
    http::write(stream, request);

    beast::flat_buffer buffer;
    http::response<http::string_body> response;
    http::read(stream, buffer, response);
    return response;
}

// A page's WebSocket connection, reading with a time limit.
class TestClient {
public:
    explicit TestClient(unsigned short port) : ws_(io_) {
        beast::get_lowest_layer(ws_).connect(
            tcp::endpoint(net::ip::make_address("127.0.0.1"), port));
        ws_.handshake("localhost", "/stream");
    }

    // Returns false if nothing arrives within the timeout or the server closed.
    // Beast applies time limits only to asynchronous operations, so the read
    // is asynchronous and the io_context runs for at most the timeout. After
    // a timeout the connection is unusable; tests read no further.
    bool read(std::string& message, bool& binary,
              std::chrono::milliseconds timeout = std::chrono::milliseconds(3000)) {
        beast::flat_buffer buffer;
        beast::error_code error;
        bool done = false;
        ws_.async_read(buffer, [&](beast::error_code result, std::size_t) {
            error = result;
            done = true;
        });

        io_.restart();
        io_.run_for(timeout);
        if (!done) {
            beast::get_lowest_layer(ws_).cancel();
            io_.restart();
            io_.run();
            return false;
        }
        if (error) {
            return false;
        }
        message = beast::buffers_to_string(buffer.data());
        binary = ws_.got_binary();
        return true;
    }

private:
    net::io_context io_;
    websocket::stream<beast::tcp_stream> ws_;
};

void WaitForClients(const ViewerServer& server, std::size_t count) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (server.clientCount() != count) {
        Require(std::chrono::steady_clock::now() < deadline,
                "Server should count " + std::to_string(count) + " clients");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void TestServesOnlyPageFiles() {
    ViewerServer server(LocalOptions());
    server.start();
    const unsigned short port = server.port();
    Require(port != 0, "Server should report the port it bound");

    auto page = Get(port, "/");
    Require(page.result() == http::status::ok, "/ should serve the page");
    Require(page.body().find("<canvas") != std::string::npos, "/ should be index.html");
    Require(page[http::field::content_type].starts_with("text/html"), "Page should be HTML");

    Require(Get(port, "/viewer.js").result() == http::status::ok, "Script should be served");
    Require(Get(port, "/viewer.css").result() == http::status::ok, "Style should be served");
    Require(Get(port, "/../ViewerServer.cc").result() == http::status::not_found,
            "Paths outside the page files should be refused");
    Require(Get(port, "/ViewerServer.h").result() == http::status::not_found,
            "Other files should be refused");
    server.stop();
}

void TestMissingWebRootIsReported() {
    ServerOptions options = LocalOptions();
    options.webRoot = "/nonexistent-viewer-root";
    ViewerServer server(options);
    server.start();
    Require(Get(server.port(), "/").result() == http::status::internal_server_error,
            "A missing page file should give a server error");
}

void TestStreamsMessages() {
    ViewerServer server(LocalOptions());
    server.start();

    // Published before anyone connects: a new page gets it on connection.
    server.publish(Channel::Status, Share("{\"type\":\"status\"}"), false);

    TestClient client(server.port());
    WaitForClients(server, 1);

    std::string message;
    bool binary = true;
    Require(client.read(message, binary), "New client should receive the latest status");
    Require(message == "{\"type\":\"status\"}" && !binary, "Status should arrive as text");

    const std::string frame("FRAM\x01\x02\x00\x03", 8);
    server.publish(Channel::Frame, Share(frame), true);
    Require(client.read(message, binary), "Client should receive a published frame");
    Require(message == frame && binary, "Frame should arrive unchanged as binary");

    server.stop();
    Require(server.clientCount() == 0, "Stop should drop all clients");
    Require(!client.read(message, binary, std::chrono::milliseconds(1000)),
            "Client should see the connection close on stop");
    server.stop();  // idempotent
}

void TestSlowClientGetsNewestOnly() {
    ViewerServer server(LocalOptions());
    server.start();
    TestClient client(server.port());
    WaitForClients(server, 1);

    // Many frames published while the client is not reading: it must not
    // receive all of them, and the last one it receives must be the newest.
    const std::string large(2 * 1024 * 1024, 'x');
    for (int i = 0; i < 50; ++i) {
        server.publish(Channel::Frame, Share("FRAM" + std::to_string(i) + large), true);
    }
    server.publish(Channel::Frame, Share("FRAMlast"), true);

    int received = 0;
    std::string message;
    bool binary = false;
    std::string last;
    while (client.read(message, binary, std::chrono::milliseconds(500))) {
        ++received;
        last = message;
    }
    Require(received < 51, "A slow client should skip stale frames");
    Require(last == "FRAMlast", "A slow client should end on the newest frame");
    server.stop();
}

void TestPortInUseIsReported() {
    ViewerServer first(LocalOptions());
    first.start();
    ViewerServer second(LocalOptions(first.port()));
    RequireThrows([&]() { second.start(); }, "Binding a used port should throw");
    first.stop();
}

void TestMapEncoding() {
    MapSnapshot map;
    map.pointPositions = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    map.pointColors = {10, 20, 30, 40, 50, 60};
    map.keyframePoses.assign(24, 0.0f);
    map.keyframePoses[3] = 7.0f;
    map.edges = {0, 1};

    const std::string encoded = EncodeMap(map);
    Require(encoded.size() == 20 + 6 * 4 + 24 * 4 + 2 * 4 + 6, "Map message size");
    Require(encoded.compare(0, 4, "MAPD") == 0, "Map tag");

    std::uint32_t counts[4];
    std::memcpy(counts, encoded.data() + 4, sizeof(counts));
    Require(counts[0] == 2 && counts[1] == 2 && counts[2] == 1 && counts[3] == 0,
            "Map header counts");

    float value = 0.0f;
    std::memcpy(&value, encoded.data() + 20 + 5 * 4, 4);
    Require(value == 6.0f, "Point positions follow the header");
    std::memcpy(&value, encoded.data() + 20 + 6 * 4 + 3 * 4, 4);
    Require(value == 7.0f, "Keyframe poses follow the points");
    Require(static_cast<unsigned char>(encoded.back()) == 60, "Colours come last");

    MapSnapshot missingColour = map;
    missingColour.pointColors.pop_back();
    RequireThrows([&]() { EncodeMap(missingColour); }, "Colour count must match points");

    MapSnapshot badEdge = map;
    badEdge.edges = {0, 2};
    RequireThrows([&]() { EncodeMap(badEdge); }, "Edges must refer to keyframes");
}

void TestStatusAndJpegEncoding() {
    StatusSnapshot status;
    status.trackingState = 2;
    status.keyframes = 3;
    const std::string json = EncodeStatus(status);
    Require(json.find("\"stateName\":\"Tracking\"") != std::string::npos, "Status names the state");
    Require(json.find("\"keyframes\":3") != std::string::npos, "Status carries counts");

    const cv::Mat image(16, 16, CV_8UC3, cv::Scalar(10, 20, 30));
    const std::string jpeg = EncodeJpeg("FRAM", image, 80);
    Require(jpeg.compare(0, 4, "FRAM") == 0, "JPEG message starts with its tag");
    Require(static_cast<unsigned char>(jpeg[4]) == 0xFF &&
            static_cast<unsigned char>(jpeg[5]) == 0xD8, "JPEG data follows the tag");
    RequireThrows([&]() { EncodeJpeg("FRAM", cv::Mat(), 80); }, "Empty images are refused");
}

}  // namespace

int main() {
    try {
        TestMapEncoding();
        TestStatusAndJpegEncoding();
        TestServesOnlyPageFiles();
        TestMissingWebRootIsReported();
        TestStreamsMessages();
        TestSlowClientGetsNewestOnly();
        TestPortInUseIsReported();
        std::cout << "test_viewer_server passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "test_viewer_server failed: " << error.what() << std::endl;
        return 1;
    }
}
