import { proxyBackendRequest } from "@/lib/server-api";

type RouteContext = {
  params: Promise<{ documentId: string }>;
};

export async function DELETE(_request: Request, context: RouteContext) {
  const { documentId } = await context.params;

  return proxyBackendRequest(
    `/ingest/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE" },
  );
}
