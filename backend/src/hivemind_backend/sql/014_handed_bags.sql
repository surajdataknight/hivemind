-- which bags the delivery partner handed over, by the numbers the packing scans gave them (bag 1, bag 2 ...), so a
-- bag short at the door can be told apart from the others.

alter table delivery.pod add column handed_bags jsonb not null default '[]';
