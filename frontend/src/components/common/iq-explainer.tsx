import { Sigma } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

/** Explains how I and Q form a complex baseband signal. */
export function IqExplainer() {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Sigma className="h-4 w-4 text-primary" /> What are I and Q?
        </CardTitle>
        <CardDescription>How RadioML frames represent a radio signal</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3 text-sm leading-relaxed text-muted-foreground">
        <p>
          A receiver mixes the RF signal down from its carrier frequency <i>f</i>
          <sub>c</sub> with two oscillators 90° apart. The result is a <b className="text-foreground">complex baseband</b>{" "}
          signal:
        </p>
        <p className="rounded-md bg-muted/40 px-3 py-2 text-center font-mono text-xs text-foreground">
          x[n] = I[n] + j·Q[n]
        </p>
        <ul className="list-disc space-y-1.5 pl-5 text-xs">
          <li>
            <b className="text-foreground">I (in-phase)</b> is the <b>real part</b>: the component aligned with cos(2π
            f<sub>c</sub>t).
          </li>
          <li>
            <b className="text-foreground">Q (quadrature)</b> is the <b>imaginary part</b>: the component aligned with
            −sin(2π f<sub>c</sub>t).
          </li>
          <li>
            The transmitted signal is recovered as{" "}
            <span className="font-mono">s(t) = I(t)·cos(2πf<sub>c</sub>t) − Q(t)·sin(2πf<sub>c</sub>t)</span>.
          </li>
          <li>
            The envelope is |x| = √(I² + Q²) and the phase is atan2(Q, I). Amplitude, phase and frequency modulations all
            show up as movements of x[n] in the I/Q plane.
          </li>
        </ul>
        <p className="text-xs">
          Each RadioML 2016.10a frame is an array of shape <span className="font-mono">(2, 128)</span>: row 0 holds I and
          row 1 holds Q. Because x[n] is complex, its spectrum is two-sided: positive and negative frequencies differ.
        </p>
      </CardContent>
    </Card>
  );
}
