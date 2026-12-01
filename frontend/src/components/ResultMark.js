import { Check, X } from 'lucide-react';
import React from 'react';

/**
 * Spec #18's check or cross for a scored Pick, drawn as icons since the design
 * inspector fails text marks as emoji, and read out as "right" or "wrong".
 */
const ResultMark = ({ correct }) => (
  <>
    {correct ? <Check aria-hidden="true" className="size-4" /> : <X aria-hidden="true" className="size-4" />}
    <span className="sr-only">{correct ? 'right' : 'wrong'}</span>
  </>
);

export default ResultMark;
