import { Check, X } from 'lucide-react';
import React from 'react';

/**
 * Spec #18's check or cross for a Pick, drawn as icons since the design
 * inspector fails text marks as emoji, and read out as "right" or "wrong".
 * Only a Scored Game the Live Record counts is marked: a Void Pick, one
 * without a result yet, or a final one the commit-time rule leaves out
 * (scored is false) gets nothing, and its caller says why.
 */
const ResultMark = ({ pick }) => {
  const correct = pick.scored === true && !pick.void ? pick.result?.correct : undefined;
  if (typeof correct !== 'boolean') return null;
  return (
    <>
      {correct ? <Check aria-hidden="true" className="size-4" /> : <X aria-hidden="true" className="size-4" />}
      <span className="sr-only">{correct ? 'right' : 'wrong'}</span>
    </>
  );
};

export default ResultMark;
