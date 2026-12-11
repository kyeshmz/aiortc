// The reliable model without the in-flight bookkeeping check, so a run can
// go on past a leaked flight size and show what it costs: a drain over a
// lossless network must always end with nothing outstanding.
import { assert, choice, g, generated, test, type Choice } from "@anomaly/tear/mbt";
import { checkDelivery, checkIdle, checkWindow, networkChoices, sctpHost, timerChoices, type Act } from "./sctp.ts";

const sctp = sctpHost(true);

export default test<Act, undefined, { sctp: typeof sctp }>({
  id: "sctp-reliable-stall",
  description: "reliable traffic never stalls: every drain ends with nothing outstanding",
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
  },
});
