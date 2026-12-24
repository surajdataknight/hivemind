// the way in, for customers and for staff: a question, and the people to come in as. each stands in the room it opens
// into, so nothing changes sides on the way in: the customer's question is on the paper where their chat will be, the
// staff's on the paper where the case file will be

import type { ReactNode } from "react";
import "./door.css";
import { Mark } from "./Mark";
import type { Group } from "./signInGroups";

export function Door({ room, title, note, ask, say, groups, busy, onPick, children }: {
  room: "shop" | "desk";
  title: string;
  note: string;
  ask: string;
  say: ReactNode;
  groups: Group[];
  busy?: boolean;
  onPick: (id: string) => void;
  children?: ReactNode;
}) {
  const question = (
    <div className="ask">
      <h2 id="door-ask">{ask}</h2>
      {say}
    </div>
  );
  return (
    <main className={`hive door ${room}-room`}>
      <section className="near">
        <header>
          <Mark />
          <h1>{title}</h1>
        </header>
        <p className="note">{note}</p>
        {room === "shop" && question}
        {children}
      </section>
      <section className="far" aria-labelledby="door-ask">
        {room === "desk" && question}
        <div className="groups">
          {groups.map((group) => (
            <div key={group.people[0].id} className="group">
              {group.title && <h3>{group.title}</h3>}
              <ul>
                {group.people.map((person) => (
                  <li key={person.id}>
                    <button type="button" disabled={busy} onClick={() => onPick(person.id)}>
                      <span className="name">{person.name}</span>
                      <span className="id">{person.id}</span>
                    </button>
                    {person.also && <small>{person.also}</small>}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}

// the empty room, while the screen behind the door is still being fetched
export const Hallway = () => (
  <div className="hive door shop-room">
    <div className="near" />
  </div>
);
