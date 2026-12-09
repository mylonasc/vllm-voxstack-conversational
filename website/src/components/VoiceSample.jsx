import React from "react";
import useBaseUrl from "@docusaurus/useBaseUrl";

/** Captioned, full-width audio player for a committed wav artifact. */
export default function VoiceSample({ src, caption, note }) {
  const url = useBaseUrl(src.replace(/^\//, ""));
  return (
    <figure className="voice-sample">
      <figcaption>{caption}</figcaption>
      <audio controls preload="none" src={url} />
      {note ? <div><small>{note}</small></div> : null}
    </figure>
  );
}
