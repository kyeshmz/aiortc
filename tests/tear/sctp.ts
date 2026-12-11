// The SCTP host shared by the models: two real RTCSctpTransport endpoints in
// the Python worker, with the network between them and their timers in the
// model's hands. Endpoint "a" sends data, endpoint "b" receives it.
import { assert, choice, expect, g, generated, host, type Choice } from "@anomaly/tear/mbt";
import { worker, type Worker } from "./python.ts";

export type Dir = "ab" | "ba";
export type Act =
  | { op: "send"; stream: number; frags: number; ordered: boolean; rexmit: number | null }
  | { op: "deliver" | "dup" | "drop"; dir: Dir; i: number }
  | { op: "timer"; side: "a" | "b"; timer: "t1" | "t3" | "reconfig" }
  | { op: "drain" };

export interface Snap {
  // `reconfig` is the stream reset retransmission timer, which only newer versions of the transport have
  a: { state: string; sentQueue: number; outboundQueue: number; flight: number; t1: boolean; t3: boolean; reconfig: boolean };
  b: { state: string; reassembly: number; rwnd: number; t1: boolean; reconfig: boolean };
  net: { ab: string[]; ba: string[] };
  idle: boolean;
  sent: { id: number; stream: number; ordered: boolean; reliable: boolean }[];
  delivered: { stream: number; id: number | null; intact: boolean }[];
  completeUnorderedUndelivered: number[];
  crashes: string[];
  initWithTag: number;
}

const RWND = 1024 * 1024;

/** `tsn` is the initial TSN a's random source hands out (any 32-bit value is a legal draw). */
export function sctpHost(handshake: boolean, opts: { tsn?: number } = {}) {
  return host<Worker, Act, unknown, Snap>({
    async open(ctx) {
      const w = worker("./sctp_worker.py");
      await w.call({ op: "reset", seed: String(ctx.seed), handshake, ...opts });
      return w;
    },
    act: async (w, action) => (await w.call<{ result: unknown }>({ op: "act", action })).result,
    observe: (w) => w.call<Snap>({ op: "observe" }),
  });
}

export type SctpHost = ReturnType<typeof sctpHost>;

/** Network actions: deliver one of the first three packets (so packets reorder), or lose one. */
export function networkChoices(s: Snap, opts: { dup?: boolean; dropBa?: boolean } = {}): Choice<Act>[] {
  const out: Choice<Act>[] = [];
  const ab = s.net.ab.length;
  const ba = s.net.ba.length;
  if (ab) out.push(generated("deliver-ab", g.object({ op: "deliver" as const, dir: "ab" as const, i: g.int(0, Math.min(ab, 3) - 1) }), 6));
  if (ba) out.push(generated("deliver-ba", g.object({ op: "deliver" as const, dir: "ba" as const, i: g.int(0, Math.min(ba, 3) - 1) }), 4));
  if (ab) out.push(generated("drop-ab", g.object({ op: "drop" as const, dir: "ab" as const, i: g.int(0, Math.min(ab, 3) - 1) }), 2));
  if (ba && opts.dropBa) out.push(generated("drop-ba", g.object({ op: "drop" as const, dir: "ba" as const, i: g.int(0, Math.min(ba, 3) - 1) })));
  if (ab && opts.dup) out.push(generated("dup-ab", g.object({ op: "dup" as const, dir: "ab" as const, i: g.int(0, Math.min(ab, 3) - 1) })));
  if (ba && opts.dup) out.push(generated("dup-ba", g.object({ op: "dup" as const, dir: "ba" as const, i: g.int(0, Math.min(ba, 3) - 1) })));
  return out;
}

export function timerChoices(s: Snap): Choice<Act>[] {
  const out: Choice<Act>[] = [];
  if (s.a.t3) out.push(choice<Act>({ op: "timer", side: "a", timer: "t3" }, 2));
  if (s.a.t1) out.push(choice<Act>({ op: "timer", side: "a", timer: "t1" }));
  if (s.b.t1) out.push(choice<Act>({ op: "timer", side: "b", timer: "t1" }));
  if (s.a.reconfig) out.push(choice<Act>({ op: "timer", side: "a", timer: "reconfig" }));
  if (s.b.reconfig) out.push(choice<Act>({ op: "timer", side: "b", timer: "reconfig" }));
  return out;
}

/** What b hands to its application must be what a sent: intact, once, and in order where ordered. */
export function checkDelivery(s: Snap) {
  expect(s.crashes, "no-crash").toEqual([]);
  const seen = new Set<number>();
  const lastOrdered = new Map<number, number>();
  for (const d of s.delivered) {
    assert(d.id !== null && d.intact, "delivered-intact", `b delivered a message that a never sent: ${JSON.stringify(d)}`);
    assert(!seen.has(d.id!), "delivered-once", `message ${d.id} was delivered twice: ${JSON.stringify(s.delivered.map((x) => x.id))}`);
    seen.add(d.id!);
    const m = s.sent[d.id!];
    if (m.ordered) {
      const prev = lastOrdered.get(m.stream) ?? -1;
      assert(d.id! > prev, "ordered-in-order", `ordered stream ${m.stream} delivered ${d.id} after ${prev}`);
      lastOrdered.set(m.stream, d.id!);
    }
  }
}

/** Receive-window bookkeeping: with nothing buffered, b advertises its whole window again. */
export function checkWindow(s: Snap) {
  if (s.b.reassembly === 0) expect(s.b.rwnd, "rwnd-restored").toEqual(RWND);
}

/** Once a has nothing outstanding and the network is empty, nothing may be left half-done. */
export function checkIdle(s: Snap) {
  if (!s.idle) return;
  expect(s.b.reassembly, "reassembly-drained-at-idle").toEqual(0);
  checkReliableAtIdle(s);
}

/** Once a has nothing outstanding, b's application has every reliable message a sent. */
export function checkReliableAtIdle(s: Snap) {
  if (!s.idle) return;
  const delivered = new Set(s.delivered.map((d) => d.id));
  const missing = s.sent.filter((m) => m.reliable && !delivered.has(m.id)).map((m) => m.id);
  expect(missing, "reliable-delivered-at-idle").toEqual([]);
}

/** a counts no bytes in flight once every chunk it sent has been acknowledged. */
export function checkFlight(s: Snap) {
  if (s.a.sentQueue === 0) expect(s.a.flight, "flight-zero-when-acked").toEqual(0);
}
