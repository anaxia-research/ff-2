# Character-table checks for the Conway groups and the Monster (GAP 4.12, CTblLib 1.3.7)
m:=CharacterTable("M");; c:=CharacterTable("Co1");; c0:=CharacterTable("2.Co1");;
Print("element orders Co1: ",Set(OrdersClassRepresentatives(c)),"\n");
Print("element orders 2.Co1: ",Set(OrdersClassRepresentatives(c0)),"\n");
Print("element orders M: ",Set(OrdersClassRepresentatives(m)),"\n");
for pair in [["Co1","M"],["2.Co1","M"],["Co1","B"],["Co1","2^24.Co1"],["Co1","2^1+24.Co1"]] do
  Print("possible class fusions ",pair[1]," -> ",pair[2],": ",
        Length(PossibleClassFusions(CharacterTable(pair[1]),CharacterTable(pair[2]))),"\n");
od;
QUIT;
