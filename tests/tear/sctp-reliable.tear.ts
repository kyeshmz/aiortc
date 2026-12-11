// Reliable messages, ordered on stream 0 and unordered on stream 3, over a
// network that reorders and loses packets in both directions, with the
// retransmission timer firing whenever it is armed. Everything sent must
// arrive once, and the sender's congestion bookkeeping must return to zero.
import { assert, choice, g, generated, test, type Choice } from "@anomaly/tear/mbt";
import { checkDelivery, checkFlight, checkIdle, checkWindow, networkChoices, sctpHost, timerChoices, type Act } from "./sctp.ts";

const sctp = sctpHost(true);

export default test<Act, undefined, { sctp: typeof sctp }>({
  id: "sctp-reliable",
  description: "reliable ordered and unordered messages over a lossy, reordering network",
  maxSteps: 20,
  hosts: { sctp },
  choices(w): Choice<Act>[] {
    const s = w.snapshots.sctp;
    return [
      generated("send", g.oneOf(
        g.object({ op: "send" as const, stream: 0, frags: g.int(1, 3), ordered: true, rexmit: null }),
        g.object({ op: "send" as const, stream: 3, frags: g.int(1, 3), ordered: false, rexmit: null }),
      ), 3),
      choice<Act>({ op: "drain" }),
      ...networkChoices(s, { dropBa: true }),
      ...timerChoices(s),
    ];
  },
  act(w, action) {
    w.hosts.sctp.send(action);
  },
  reply(w, sent, reply) {
    if (sent.action.op !== "drain") return;
    const r = reply as { rounds: number; idle: boolean };
    assert(r.idle, "drain-reaches-idle", `a still has data outstanding after ${r.rounds} rounds`);
  },
  check(w) {
    const s = w.snapshots.sctp;
    checkDelivery(s);
    checkWindow(s);
    checkIdle(s);
    checkFlight(s);
  },
});
