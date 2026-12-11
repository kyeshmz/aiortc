// An unordered, partially reliable channel (maxRetransmits=0) over a network
// that reorders and loses packets. A message whose fragments have all reached
// b must be handed to b's application right away: nothing orders it behind
// another message.
import { choice, expect, g, generated, test, type Choice } from "@anomaly/tear/mbt";
import { checkDelivery, checkWindow, networkChoices, sctpHost, timerChoices, type Act } from "./sctp.ts";

const sctp = sctpHost(true);

export default test<Act, undefined, { sctp: typeof sctp }>({
  id: "sctp-unordered-pr",
  description: "unordered maxRetransmits=0 messages over a lossy, reordering network",
  maxSteps: 16,
  hosts: { sctp },
  choices(w): Choice<Act>[] {
    const s = w.snapshots.sctp;
    return [
      generated("send", g.object({ op: "send" as const, stream: 1, frags: g.int(1, 2), ordered: false, rexmit: 0 }), 3),
      ...networkChoices(s),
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
    expect(s.completeUnorderedUndelivered, "unordered-complete-delivered").toEqual([]);
  },
});
