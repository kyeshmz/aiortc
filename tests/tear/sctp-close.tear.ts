// A negotiated, reliable, ordered data channel: a sends messages, then closes
// the channel, over a network that reorders and loses packets. Closing resets
// the stream (RFC 8831 section 6.7), which must not lose what was sent before
// it, and must finish.
import { assert, choice, g, generated, host, test, type Choice } from "@anomaly/tear/mbt";
import { worker, type Worker } from "./python.ts";
import { checkDelivery, checkIdle, checkWindow, networkChoices, timerChoices, type Act as SctpAct, type Snap as SctpSnap } from "./sctp.ts";

type Act = SctpAct | { op: "channel-send"; frags: number } | { op: "channel-close" };
type Snap = SctpSnap & { channels: string[] };

const sctp = host<Worker, Act, unknown, Snap>({
  async open(ctx) {
    const w = worker("./sctp_worker.py");
    await w.call({ op: "reset", seed: String(ctx.seed), handshake: true, channels: true });
    return w;
  },
  act: async (w, action) => (await w.call<{ result: unknown }>({ op: "act", action })).result,
  observe: (w) => w.call<Snap>({ op: "observe" }),
});

export default test<Act, undefined, { sctp: typeof sctp }>({
  id: "sctp-close",
  description: "send on a data channel, close it, and lose or reorder packets",
  maxSteps: 16,
  hosts: { sctp },
  choices(w): Choice<Act>[] {
    const s = w.snapshots.sctp;
    const open = s.channels[0] === "open";
    return [
      choice<Act>({ op: "drain" }),
      ...(open ? [generated("send", g.object({ op: "channel-send" as const, frags: g.int(1, 3) }), 3)] : []),
      ...(open ? [choice<Act>({ op: "channel-close" })] : []),
      ...networkChoices(s, { dropBa: true }),
      ...timerChoices(s),
    ];
  },
  act(w, action) {
    w.hosts.sctp.send(action);
  },
  check(w) {
    const s = w.snapshots.sctp;
    checkDelivery(s);
    checkWindow(s);
    checkIdle(s);
    if (s.idle) assert(!s.channels.includes("closing"), "close-completes", `channels stuck closing: ${s.channels}`);
  },
});
