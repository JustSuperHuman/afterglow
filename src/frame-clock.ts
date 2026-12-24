/** Knows when the picture has stopped changing, so a paused dancer costs next to nothing. */
export class Stillness {
  private seen = ''; private until = 0;
  /** Draw at full speed for a moment: long enough for colors to blend and the dancer to settle. */
  wake(now: number, ms = 3500) { this.until = Math.max(this.until, now + ms); }
  /** `picture` names everything that decides what is on screen. */
  rests(now: number, picture: string) { if (picture !== this.seen) { this.seen = picture; this.wake(now); } return now >= this.until; }
}

/** Pace drawing independently of monitor refresh. Audio remains the source of time. */
export class FrameClock {
  private next = 0;
  private rate = 60;
  due(now: number, fps = 60) {
    if (fps !== this.rate) { this.next = now; this.rate = fps; }
    if (now + .75 < this.next) return false;
    const period = 1000 / fps;
    this.next = now - this.next > period * 2 ? now + period : this.next + period;
    return true;
  }
}
