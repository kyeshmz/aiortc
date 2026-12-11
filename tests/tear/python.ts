// A long-lived Python worker shared by every trial of a run: each request is
// one JSON line on its stdin, each reply one JSON line on its stdout.
import { fileURLToPath } from "node:url";

const python = process.env.TEAR_PYTHON ?? "python3";

export class Worker {
  private proc;
  private reader;
  private buffer = "";
  private decoder = new TextDecoder();

  constructor(script: string) {
    this.proc = Bun.spawn([python, "-u", fileURLToPath(new URL(script, import.meta.url))], {
      stdin: "pipe",
      stdout: "pipe",
      stderr: "inherit",
    });
    this.reader = this.proc.stdout.getReader();
  }

  async call<T = any>(request: object): Promise<T> {
    this.proc.stdin.write(JSON.stringify(request) + "\n");
    await this.proc.stdin.flush();
    let newline = this.buffer.indexOf("\n");
    while (newline < 0) {
      const { value, done } = await this.reader.read();
      if (done) throw new Error(`the Python worker exited (${python}; TEAR_PYTHON selects an interpreter that has aiortc's dependencies)`);
      this.buffer += this.decoder.decode(value, { stream: true });
      newline = this.buffer.indexOf("\n");
    }
    const line = this.buffer.slice(0, newline);
    this.buffer = this.buffer.slice(newline + 1);
    const reply = JSON.parse(line);
    if (reply && typeof reply === "object" && "error" in reply) throw new Error(reply.error);
    return reply as T;
  }
}

const shared = new Map<string, Worker>();
export function worker(script: string): Worker {
  let w = shared.get(script);
  if (!w) shared.set(script, (w = new Worker(script)));
  return w;
}
