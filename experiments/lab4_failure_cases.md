# Lab 4 Failure Cases: Proposed Memory Network

Five concrete errors of the proposed model on the locked test set,
taken from experiments/predictions/proposed_test_predictions.npz.
Attention is the model's own final-hop attention over the 50-sentence
memory window. Story sentences are numbered by their position in
that window (the most recent 50 sentences before the question).

## Case 1: test sample 1847, Task 2

Question: Where is the apple?
True answer: kitchen. Predicted: garden (confidence 0.945).
Gold supporting sentences (window positions): [10, 11].
Model's top attended sentence: position 7, attention 0.999: "John went to the garden."

Story as the model saw it (memory window):

0: Mary travelled to the office.
1: Daniel grabbed the football there.
2: Mary journeyed to the garden.
3: Daniel dropped the football.
4: Sandra moved to the office.
5: Daniel grabbed the football there.
6: Daniel travelled to the office.
7: John went to the garden. [TOP ATTENDED]
8: John grabbed the apple there.
9: John discarded the apple.
10: Mary took the apple there. [GOLD SUPPORTING]
11: Mary went back to the kitchen. [GOLD SUPPORTING]

Root cause:

The final hop put its largest attention weight (0.999) on sentence 7, which is not one of the gold supporting sentences [10, 11]. The attention landed on a plausible but wrong fact, and the classifier answered from it: the attended sentence points to 'garden', the model's answer, instead of the supporting chain that proves 'kitchen'. This is an attention selection error, not a capacity error: the correct sentences were inside the memory window.

## Case 2: test sample 2244, Task 3

Question: Where was the milk before the kitchen?
True answer: office. Predicted: garden (confidence 0.977).
Gold supporting sentences (window positions): [23, 33, 46].
Model's top attended sentence: position 38, attention 0.991: "Daniel moved to the garden."

Story as the model saw it (memory window):

0: Daniel went to the kitchen.
1: Sandra went to the bathroom.
2: John travelled to the bathroom.
3: Sandra moved to the bedroom.
4: John journeyed to the office.
5: Sandra went to the bathroom.
6: Sandra travelled to the garden.
7: Sandra dropped the football there.
8: Daniel took the apple.
9: Daniel put down the apple.
10: Sandra travelled to the hallway.
11: Daniel travelled to the garden.
12: Daniel grabbed the football.
13: Mary got the apple.
14: Daniel travelled to the hallway.
15: John went back to the garden.
16: John went back to the office.
17: Sandra travelled to the kitchen.
18: John went back to the bathroom.
19: Daniel left the football.
20: Mary journeyed to the office.
21: John moved to the kitchen.
22: Daniel took the milk.
23: Daniel travelled to the office. [GOLD SUPPORTING]
24: Mary put down the apple.
25: Sandra travelled to the garden.
26: Sandra travelled to the hallway.
27: Mary went to the garden.
28: John journeyed to the office.
29: Daniel picked up the apple.
30: Sandra travelled to the kitchen.
31: Sandra journeyed to the bedroom.
32: John journeyed to the hallway.
33: Daniel went back to the kitchen. [GOLD SUPPORTING]
34: John moved to the kitchen.
35: Daniel put down the apple.
36: Sandra travelled to the kitchen.
37: Sandra grabbed the apple.
38: Daniel moved to the garden. [TOP ATTENDED]
39: Sandra discarded the apple there.
40: Mary moved to the hallway.
41: Mary picked up the football.
42: Mary dropped the football.
43: Sandra travelled to the bedroom.
44: John grabbed the apple.
45: Mary grabbed the football.
46: Daniel discarded the milk. [GOLD SUPPORTING]
47: Mary journeyed to the bathroom.
48: John put down the apple.
49: Daniel journeyed to the bathroom.

Root cause:

The final hop put its largest attention weight (0.991) on sentence 38, which is not one of the gold supporting sentences [23, 33, 46]. The attention landed on a plausible but wrong fact, and the classifier answered from it: the attended sentence points to 'garden', the model's answer, instead of the supporting chain that proves 'office'. This is an attention selection error, not a capacity error: the correct sentences were inside the memory window.

## Case 3: test sample 2881, Task 3

Question: Where was the football before the garden?
True answer: bathroom. Predicted: bedroom (confidence 0.977).
Gold supporting sentences (window positions): [25, 26, 49].
Model's top attended sentence: position 37, attention 0.991: "John went back to the bedroom."

Story as the model saw it (memory window):

0: Daniel dropped the apple.
1: Daniel travelled to the garden.
2: Mary got the apple.
3: John put down the football.
4: John took the football.
5: John moved to the bathroom.
6: Mary left the apple.
7: John left the football.
8: Sandra went back to the bedroom.
9: Mary took the apple there.
10: John got the football.
11: Sandra travelled to the hallway.
12: John journeyed to the garden.
13: Sandra went back to the kitchen.
14: Daniel journeyed to the kitchen.
15: John dropped the football.
16: Mary travelled to the garden.
17: Daniel got the milk.
18: Mary took the football.
19: Mary left the football.
20: John grabbed the football.
21: Daniel went to the bedroom.
22: Daniel dropped the milk there.
23: Daniel went to the office.
24: Mary dropped the apple.
25: John travelled to the bathroom. [GOLD SUPPORTING]
26: John moved to the garden. [GOLD SUPPORTING]
27: John took the apple.
28: Daniel moved to the hallway.
29: John left the apple.
30: Sandra moved to the office.
31: Mary travelled to the bathroom.
32: John grabbed the apple.
33: Mary journeyed to the hallway.
34: Daniel went back to the garden.
35: Daniel moved to the kitchen.
36: Sandra went to the kitchen.
37: John went back to the bedroom. [TOP ATTENDED]
38: John got the milk.
39: Sandra moved to the bedroom.
40: Daniel went to the bedroom.
41: Daniel went back to the kitchen.
42: Sandra went to the garden.
43: Daniel went to the garden.
44: Sandra went to the bathroom.
45: Sandra moved to the office.
46: John dropped the apple.
47: Daniel journeyed to the kitchen.
48: Mary went back to the office.
49: John left the football there. [GOLD SUPPORTING]

Root cause:

The final hop put its largest attention weight (0.991) on sentence 37, which is not one of the gold supporting sentences [25, 26, 49]. The attention landed on a plausible but wrong fact, and the classifier answered from it: the attended sentence points to 'bedroom', the model's answer, instead of the supporting chain that proves 'bathroom'. This is an attention selection error, not a capacity error: the correct sentences were inside the memory window.

## Case 4: test sample 1309, Task 2

Question: Where is the milk?
True answer: bathroom. Predicted: bedroom (confidence 0.940).
Gold supporting sentences (window positions): [2, 10].
Model's top attended sentence: position 11, attention 0.986: "Mary went back to the bedroom."

Story as the model saw it (memory window):

0: Mary grabbed the milk there.
1: John picked up the apple there.
2: Mary went to the bathroom. [GOLD SUPPORTING]
3: Daniel moved to the garden.
4: John put down the apple.
5: Mary left the milk.
6: John went to the bathroom.
7: Daniel went back to the kitchen.
8: Mary picked up the milk there.
9: Sandra moved to the bedroom.
10: Mary left the milk. [GOLD SUPPORTING]
11: Mary went back to the bedroom. [TOP ATTENDED]
12: Daniel went back to the bedroom.
13: Daniel journeyed to the garden.

Root cause:

The final hop put its largest attention weight (0.986) on sentence 11, which is not one of the gold supporting sentences [2, 10]. The attention landed on a plausible but wrong fact, and the classifier answered from it: the attended sentence points to 'bedroom', the model's answer, instead of the supporting chain that proves 'bathroom'. This is an attention selection error, not a capacity error: the correct sentences were inside the memory window.

## Case 5: test sample 2639, Task 3

Question: Where was the football before the bedroom?
True answer: kitchen. Predicted: garden (confidence 0.976).
Gold supporting sentences (window positions): [33, 38, 39].
Model's top attended sentence: position 34, attention 0.983: "John moved to the garden."

Story as the model saw it (memory window):

0: Mary took the football.
1: Daniel went back to the hallway.
2: Sandra moved to the kitchen.
3: Mary put down the football.
4: Mary went back to the bathroom.
5: John went back to the hallway.
6: Mary went back to the garden.
7: Daniel took the milk there.
8: Daniel went back to the bedroom.
9: John went back to the bedroom.
10: John journeyed to the office.
11: Daniel moved to the office.
12: John grabbed the football there.
13: Daniel discarded the milk.
14: John discarded the football.
15: Sandra went to the garden.
16: Daniel went back to the bedroom.
17: Sandra journeyed to the bedroom.
18: John grabbed the football there.
19: Mary travelled to the kitchen.
20: Daniel journeyed to the bathroom.
21: Mary journeyed to the hallway.
22: John discarded the football.
23: John picked up the football there.
24: Sandra went to the office.
25: John put down the football.
26: Sandra got the milk.
27: John picked up the football there.
28: Mary moved to the garden.
29: Sandra dropped the milk there.
30: John dropped the football.
31: Sandra took the football.
32: John journeyed to the bedroom.
33: Sandra travelled to the kitchen. [GOLD SUPPORTING]
34: John moved to the garden. [TOP ATTENDED]
35: Daniel went back to the garden.
36: Sandra picked up the apple.
37: Daniel travelled to the bedroom.
38: Sandra went to the bedroom. [GOLD SUPPORTING]
39: Sandra discarded the football. [GOLD SUPPORTING]

Root cause:

The final hop put its largest attention weight (0.983) on sentence 34, which is not one of the gold supporting sentences [33, 38, 39]. The attention landed on a plausible but wrong fact, and the classifier answered from it: the attended sentence points to 'garden', the model's answer, instead of the supporting chain that proves 'kitchen'. This is an attention selection error, not a capacity error: the correct sentences were inside the memory window.
