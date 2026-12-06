#include "gstreamer/gst_ptr.h"
#include "pipeline/pipeline_observer.h"
#include "utils/scope_exit.h"

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>

int main() {
    using namespace streambrew;
    gst_init(nullptr, nullptr);
    gst::ObjectPtr<GstElement> pipeline(gst_parse_launch(
        "videotestsrc num-buffers=5 ! appsink name=frames wait-on-eos=false sync=false", nullptr));
    if (!pipeline) {
        return 2;
    }
    utils::ScopeExit stop([&]() noexcept { gst_element_set_state(pipeline.get(), GST_STATE_NULL); });
    gst::ObjectPtr<GstElement> sink(gst_bin_get_by_name(GST_BIN(pipeline.get()), "frames"));
    gst::ObjectPtr<GstBus> bus(gst_element_get_bus(pipeline.get()));
    const auto started = gst_element_set_state(pipeline.get(), GST_STATE_PLAYING);
    gst::MessagePtr eos(gst_bus_timed_pop_filtered(bus.get(), 3 * GST_SECOND, GST_MESSAGE_EOS));
    if (!sink || !eos || started == GST_STATE_CHANGE_FAILURE) {
        return 2;
    }

    // Playback has ended, but the appsink has five buffered frames.
    std::promise<void> eos_observed;
    auto observed = eos_observed.get_future();
    RunOptions options;
    options.warning_handler = [&](const std::string &) { eos_observed.set_value(); };
    const std::atomic<bool> stopped{false};
    PipelineObserver observer(sink.get(), bus.get(), options, stopped);
    gst_bus_post(bus.get(), eos.release());
    gst::ErrorPtr warning(g_error_new_literal(GST_CORE_ERROR, GST_CORE_ERROR_FAILED, "EOS observed"));
    gst_bus_post(bus.get(), gst_message_new_warning(GST_OBJECT(pipeline.get()), warning.get(), nullptr));
    observer.start(started);
    if (observed.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
        return 2;
    }

    int frames = 0;
    while (auto sample = observer.next_frame()) {
        ++frames;
        observer.frame_processed();
    }
    const auto result = observer.finish();
    std::cout << "Delivered " << frames << "/5 buffered frames after EOS\n";
    return result == RunResult::EndOfStream && frames == 5 ? 0 : 1;
}
