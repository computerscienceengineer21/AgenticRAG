import { proxyBackendRequest } from "@/lib/server-api";

export async function POST(request: Request) {
  const body = await request.text();

  return proxyBackendRequest("/query", {
    method: "POST",
    headers: {
      "content-type": request.headers.get("content-type") ?? "application/json",
    },
    body,
  });
}
