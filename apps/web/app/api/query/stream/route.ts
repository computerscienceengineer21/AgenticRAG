export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const BACKEND_API_BASE_URL =
  process.env.API_BASE_URL ??
  process.env.NEXT_PUBLIC_API_BASE_URL ??
  "http://127.0.0.1:8000/api/v1";

export async function POST(request: Request) {
  const body = await request.text();

  try {
    const response = await fetch(`${BACKEND_API_BASE_URL}/query/stream`, {
      method: "POST",
      headers: {
        "content-type":
          request.headers.get("content-type") ?? "application/json",
        accept: "text/event-stream",
      },
      body,
      cache: "no-store",
    });

    if (!response.ok || !response.body) {
      const detail = await response.text().catch(() => response.statusText);
      return Response.json(
        { detail: detail || response.statusText },
        { status: response.status || 502 },
      );
    }

    return new Response(response.body, {
      status: response.status,
      headers: {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache, no-transform",
        connection: "keep-alive",
        "x-accel-buffering": "no",
      },
    });
  } catch {
    return Response.json(
      { detail: `Unable to reach backend API at ${BACKEND_API_BASE_URL}` },
      { status: 502 },
    );
  }
}
