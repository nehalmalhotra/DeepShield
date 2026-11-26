export function upsertMemberById(members, update) {
  if (!update || typeof update.member_id !== "string" || !update.member_id) {
    return members;
  }

  const index = members.findIndex(member => member.member_id === update.member_id);
  if (index < 0) return [...members, update];

  return members.map((member, memberIndex) => (
    memberIndex === index ? { ...member, ...update } : member
  ));
}

export function membersWithStableIds(members) {
  if (!Array.isArray(members)) return [];
  return members.filter(member => (
    member
    && typeof member.member_id === "string"
    && member.member_id.length > 0
  ));
}
