export const search = (items, term) => items.filter((i) => i.name.toLowerCase().includes(term.toLowerCase()));
