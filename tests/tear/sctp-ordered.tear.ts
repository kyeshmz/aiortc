// An ordered, partially reliable channel (maxRetransmits=0) with messages of
// up to four fragments, over a network that reorders and loses packets. Once
// the sender has nothing outstanding, the receiver must not be left holding
// chunks it can never deliver.
import { choice, g, generated, test, type Choice } from "@anomaly/tear/mbt";
import { checkDelivery, checkIdle, checkWindow, networkChoices, sctpHost, timerChoices, type Act } from "./sctp.ts";

const sctp = sctpHost(true);

export default test<Act, undefined, { sctp: typeof sctp }>({
  id: "sctp-ordered-pr",
  description: "ordered maxRetransmits=0 messages over a lossy, reordering network",
  maxSteps: 16,
  hosts: { sctp },
  choices(w): Choice<Act>[] {
    const s = w.snapshots.sctp;
    return [
      generated("send", g.object({ op: "send" as const, stream: 2, frags: g.int(1, 4), ordered: true, rexmit: 0 }), 3),
      choice<Act>({ op: "drain" }),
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
    checkIdle(s);
  },
});
