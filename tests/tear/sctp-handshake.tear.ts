// Both endpoints initiate the association (RFC 8841 section 9.3) over a
// network that reorders, duplicates and loses packets, then a sends ordered
// reliable messages. Late or duplicated handshake packets must not disturb an
// established association.
import { assert, choice, expect, g, generated, knownBug, test, type Choice } from "@anomaly/tear/mbt";
import { checkDelivery, checkIdle, checkWindow, networkChoices, sctpHost, timerChoices, type Act } from "./sctp.ts";

const sctp = sctpHost(false);

export default test<Act, undefined, { sctp: typeof sctp }>({
  id: "sctp-handshake",
  description: "simultaneous INITs, duplicated packets, then reliable ordered data",
  maxSteps: 20,
  hosts: { sctp },
  choices(w): Choice<Act>[] {
    const s = w.snapshots.sctp;
    return [
      choice<Act>({ op: "drain" }),
      ...(s.a.state === "ESTABLISHED"
        ? [generated("send", g.object({ op: "send" as const, stream: 0, frags: g.int(1, 2), ordered: true, rexmit: null }), 3)]
        : []),
      ...networkChoices(s, { dup: true, dropBa: true }),
      ...timerChoices(s),
    ];
  },
  act(w, action) {
    w.hosts.sctp.send(action);
  },
  reply(w, sent, reply) {
    if (sent.action.op !== "drain") return;
    const r = reply as { rounds: number; idle: boolean; established: boolean };
    // Over a lossless network an established association acknowledges everything.
    if (r.established) assert(r.idle, "drain-reaches-idle", `a still has data outstanding after ${r.rounds} rounds`);
  },
  check(w) {
    const s = w.snapshots.sctp;
    checkDelivery(s);
    checkWindow(s);
    checkIdle(s);
    if (s.idle && !s.a.t1 && !s.b.t1) {
      const established = s.a.state === "ESTABLISHED" && s.b.state === "ESTABLISHED";
      // A retransmitted INIT carries the peer's tag instead of 0 and is dropped.
      if (!established && s.initWithTag > 0) knownBug("init-retransmit-nonzero-tag");
      expect([s.a.state, s.b.state], "handshake-completes").toEqual(["ESTABLISHED", "ESTABLISHED"]);
    }
  },
});
