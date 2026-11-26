import { describe, expect, it } from "vitest";

import { membersWithStableIds, upsertMemberById } from "./memberRoster.js";

describe("member roster identity", () => {
  it("keeps members with matching masked phone suffixes distinct", () => {
    const alice = {
      member_id: "member-alice",
      name: "Alice",
      phone_masked: "******3210",
      state: "green",
    };
    const bob = {
      member_id: "member-bob",
      name: "Bob",
      phone_masked: "******3210",
      state: "yellow",
    };

    const roster = upsertMemberById(upsertMemberById([], alice), bob);

    expect(roster).toHaveLength(2);
    expect(roster.map(member => member.member_id)).toEqual([
      "member-alice",
      "member-bob",
    ]);
  });

  it("reconciles updates only by member_id and ignores entries without one", () => {
    const alice = {
      member_id: "member-alice",
      name: "Alice",
      phone_masked: "******3210",
      state: "green",
    };
    const bob = {
      member_id: "member-bob",
      name: "Bob",
      phone_masked: "******3210",
      state: "yellow",
    };

    const roster = upsertMemberById(
      upsertMemberById([alice, bob], { ...bob, state: "red" }),
      { name: "Spoofed", phone_masked: "******3210", state: "red" },
    );

    expect(roster).toHaveLength(2);
    expect(roster[0].state).toBe("green");
    expect(roster[1].state).toBe("red");
    expect(membersWithStableIds([...roster, { name: "invalid" }])).toEqual(roster);
  });
});
