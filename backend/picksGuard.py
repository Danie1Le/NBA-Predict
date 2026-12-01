"""
The append-only guard for the Picks file (docs/adr/0002).

Picks are only ever appended. The guard compares two versions of the Picks
file and reports every existing row that was changed, reordered or removed.
"""

import csv


def append_only_problems(old_text, new_text):
    """
    What breaks the append-only rule going from old_text to new_text, one
    message per problem; an empty list means the new version only appends.
    Rows are compared as exact lines.
    """
    old, new = old_text.splitlines(), new_text.splitlines()
    new_by_id = {}
    for number, line in enumerate(new, 1):
        new_by_id.setdefault(_game_id(line), (number, line))

    problems = []
    for number, line in enumerate(old, 1):
        if number <= len(new) and new[number - 1] == line:
            continue
        label = _label(number, line)
        if line in new:
            continue
        match = new_by_id.get(_game_id(line))
        if match:
            problems.append(f'{label} was edited.\n  before: {line}\n  after:  {match[1]}')
        else:
            problems.append(f'{label} was removed.\n  was: {line}')
    if problems:
        return problems

    # Every existing row is still there, so any difference is a reorder.
    for number, (before, after) in enumerate(zip(old, new), 1):
        if before != after:
            return [f'Existing rows were reordered: {_label(number, before)} now holds '
                    f'the Pick for GAME_ID {_game_id(after)}.']
    return []


def _game_id(line):
    fields = next(csv.reader([line]), [''])
    return fields[0] if fields else ''


def _label(number, line):
    if number == 1:
        return 'Line 1 (the header)'
    return f'Line {number} (the Pick for GAME_ID {_game_id(line)})'
