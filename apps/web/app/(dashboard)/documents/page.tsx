import { DocumentsRightPanelSlot } from "@/components/documents/documents-right-panel-slot";
import { DocumentTable } from "@/components/documents/document-table";

export default function DocumentsPage() {
  return (
    <>
      <DocumentsRightPanelSlot />
      <DocumentTable />
    </>
  );
}
