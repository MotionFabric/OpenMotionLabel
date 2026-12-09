import { afterEach, describe, expect, it, vi } from "vitest";

import { readLink } from "../link";
import { api, authenticate, uploadFile } from "./client";

// The UI must work under any path prefix a reverse proxy strips, so it never asks for an
// absolute "/api/…" URL: a relative "api/…" resolves against the page wherever it is served.

afterEach(() => {
  vi.unstubAllGlobals();
});

function recordFetches(): string[] {
  const urls: string[] = [];
  vi.stubGlobal("fetch", (url: string) => {
    urls.push(url);
    const binary = /\/(points|filtered)\b/.test(url);
    return Promise.resolve(new Response(binary ? new ArrayBuffer(0) : "{}", { headers: { "X-OML-Shape": "0" } }));
  });
  return urls;
}

describe("API URLs", () => {
  it("are relative to the page", async () => {
    const urls = recordFetches();
    await api.info();
    await api.files("S01/M0");
    await api.openTrial("S01/M0/walk 1.c3d");
    await api.points("t1");
    await api.markerset("cgm11");
    await api.pycgm2Status(true);
    await api.filtered("t1", "LASI");
    expect(urls).toEqual([
      "api/info",
      "api/files?dir=S01%2FM0",
      "api/trials",
      "api/trials/t1/points",
      "api/markersets/cgm11",
      "api/pycgm2?refresh=true",
      "api/trials/t1/filtered?label=LASI",
    ]);
  });

  it("are relative for uploads too", () => {
    const opened: string[] = [];
    class FakeRequest {
      upload = {};
      open(_method: string, url: string) {
        opened.push(url);
      }
      setRequestHeader() {}
      send() {}
    }
    vi.stubGlobal("XMLHttpRequest", FakeRequest);
    void uploadFile(new File(["c3d"], "walk 1.c3d"), { subject: "S01", session: "M0", overwrite: false });
    expect(opened).toEqual(["api/uploads?subject=S01&session=M0&name=walk+1.c3d&overwrite=false"]);
  });
});

describe("a token link", () => {
  it("keeps a link to a trial when it trades the token for a cookie", async () => {
    const replaced: string[] = [];
    const sent: unknown[] = [];
    vi.stubGlobal("window", {
      location: { pathname: "/label/", search: "?token=abc&open=S01/M0/walk01.c3d&frame=12", hash: "" },
      history: { replaceState: (_state: unknown, _title: string, url: string) => replaced.push(url) },
    });
    vi.stubGlobal("fetch", (url: string, init: RequestInit) => {
      sent.push([url, init.body]);
      return Promise.resolve(new Response("{}"));
    });
    await authenticate();
    expect(sent).toEqual([["api/auth", JSON.stringify({ token: "abc" })]]);
    expect(replaced).toHaveLength(1);
    const [address] = replaced;
    expect(address.startsWith("/label/?")).toBe(true);
    expect(address).not.toContain("token");
    expect(readLink(address.slice("/label/".length))).toEqual({
      open: "S01/M0/walk01.c3d",
      markerset: null,
      frame: 12,
      marker: null,
    });
  });
});
