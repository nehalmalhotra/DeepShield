// Badge for a tile: the four states the call UI shows.
//   green  Verified       yellow Being checked
//   red    Failed         grey   Unverified (offline, stale, not in the
//                                 DeepShield room, or no state yet) -- shown
//                                 neutrally; the user decides.
export function tileBadge(state) {
  switch (state) {
    case "green": return { kind: "green", label: "Verified" };
    case "yellow": return { kind: "yellow", label: "Being checked" };
    case "red": return { kind: "red", label: "Failed" };
    default: return { kind: "grey", label: "Unverified" };
  }
}
