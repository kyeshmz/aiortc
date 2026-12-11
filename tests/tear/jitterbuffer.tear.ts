// A video JitterBuffer (capacity 8, so the overflow paths are reachable) fed
// with frames of one to three packets, starting just before the sequence
// number wraps, over a network that reorders, duplicates and loses packets.
// Every frame it hands to the decoder must be one whole frame, newer than the
// last one.
import { assert, expect, g, generated, host, test, type Choice } from "@anomaly/tear/mbt";
import { worker, type Worker } from "./python.ts";

type Act = { op: "send"; packets: number } | { op: "deliver" | "dup" | "drop"; i: number };
interface Frame { timestamp: number; parts: [number, number][] }
interface Snap { inflight: number; frames: number[]; emitted: Frame[]; crashes: string[] }

const jitter = host<Worker, Act, unknown, Snap>({
  async open(ctx) {
    const w = worker("./jitter_worker.py");
    await w.call({ op: "reset", seed: String(ctx.seed), capacity: 8 });
    return w;
  },
  act: async (w, action) => (await w.call<{ result: unknown }>({ op: "act", action })).result,
  observe: (w) => w.call<Snap>({ op: "observe" }),
});

export default test<Act, undefined, { jitter: typeof jitter }>({
  id: "jitterbuffer-video",
  description: "frames through a small video jitter buffer over a lossy, reordering network",
  maxSteps: 24,
  hosts: { jitter },
  choices(w): Choice<Act>[] {
    const n = w.snapshots.jitter.inflight;
    const i = g.int(0, Math.max(0, Math.min(n, 4) - 1));
    return [
      generated("send", g.object({ op: "send" as const, packets: g.int(1, 3) }), 2),
      ...(n
        ? [
            generated("deliver", g.object({ op: "deliver" as const, i }), 6),
            generated("drop", g.object({ op: "drop" as const, i })),
            generated("dup", g.object({ op: "dup" as const, i })),
          ]
        : []),
    ];
  },
  act(w, action) {
    w.hosts.jitter.send(action);
  },
  check(w) {
    const s = w.snapshots.jitter;
    expect(s.crashes, "no-crash").toEqual([]);
    let last = -1;
    for (const f of s.emitted) {
      const ks = new Set(f.parts.map(([k]) => k));
      assert(ks.size === 1, "frame-single", `a frame mixes packets of frames ${[...ks]}: ${JSON.stringify(f.parts)}`);
      const k = f.parts[0][0];
      expect(f.timestamp, "frame-timestamp").toEqual(k * 3000);
      const js = f.parts.map(([, j]) => j);
      assert(js.every((j, x) => x === 0 || j === js[x - 1] + 1), "frame-contiguous", `frame ${k} has a gap: ${JSON.stringify(js)}`);
      assert(k > last, "frames-increasing", `frame ${k} emitted after frame ${last}`);
      last = k;
    }
  },
});
