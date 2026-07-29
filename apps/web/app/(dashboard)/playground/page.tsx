import { ChatPanel } from "@/components/playground/chat-panel";
import { RightPanelSlot } from "@/components/playground/right-panel-slot";
import { SourcesPanel } from "@/components/playground/sources-panel";

export default function PlaygroundPage() {
  return (
    <>
      {/* Register PipelineView into the shell's right-panel slot */}
      <RightPanelSlot />

      <div className="grid h-full gap-4 xl:grid-cols-[280px_minmax(0,1fr)]">
        {/* Left — Sources */}
        <SourcesPanel />

        {/* Center — Chat */}
        <ChatPanel />
      </div>
    </>
  );
}
