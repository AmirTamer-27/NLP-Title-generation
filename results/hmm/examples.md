# HMM qualitative examples (test set)

Selected by the HMM's ROUGE-L F1 against the reference: 7 best, 7 worst, 6 random (seed 0). Tokens are shown as the models see them (lowercased, tokenized).

## Best

**Test #3176** (HMM ROUGE-L F1 = 0.960)

- Source: jamaican sprinter usain bolt failed to finish the last ever race of his career , getting injured in the final leg of the 4x100-metre relay at the iaaf world championships . jamaica did n't finish as great britain and ni set a national record to win the race . bolt had finished with a bronze in the 100-metre sprint , his career 's last solo race .
- Reference: **usain bolt fails to finish the last ever race of his career**
- HMM: usain bolt failed to finish the last ever race of his career , getting
- HMM (no LM): jamaican sprinter usain bolt failed to finish the last ever race of his career
- Lead-10: jamaican sprinter usain bolt failed to finish the last ever
- Lead-14: jamaican sprinter usain bolt failed to finish the last ever race of his career

**Test #5609** (HMM ROUGE-L F1 = 0.960)

- Source: indians make up over 90 % hiv-infected kids and teens in south asia , according to a report by the un international children 's emergency fund . an estimated 1,20,000 children and adolescents aged 0-19 were living with hiv in india in 2017 , followed by pakistan 's 5,800 , nepal 's 1600 and bangladesh 's less than 1000 . globally , 3 million children and adolescents are living with hiv .
- Reference: **indians make up over 90 % hiv-infected kids , teens in south asia**
- HMM: indians make up over 90 % hiv-infected kids and teens in south asia ,
- HMM (no LM): indians make up over 90 % hiv-infected kids and teens in south asia ,
- Lead-10: indians make up over 90 % hiv-infected kids and teens
- Lead-14: indians make up over 90 % hiv-infected kids and teens in south asia ,

**Test #8987** (HMM ROUGE-L F1 = 0.917)

- Source: former indian cricketer virender sehwag dressed up as a 'baba ' to bless team india for their on-going test series against england . sehwag , who wore black sunglasses alongside wearing rudraksh malas around his neck and arms , captioned his instagram post , " arzi hamaari , marzi aapki ! mera aashirvad sada hai team india ke saath # jaibhole " .
- Reference: **virender sehwag dresses up as a 'baba ' to bless team india**
- HMM: indian cricketer virender sehwag dressed up as a 'baba ' to bless team india
- HMM (no LM): former indian cricketer virender sehwag dressed up as a 'baba ' to bless team
- Lead-10: former indian cricketer virender sehwag dressed up as a 'baba
- Lead-14: former indian cricketer virender sehwag dressed up as a 'baba ' to bless team

**Test #7414** (HMM ROUGE-L F1 = 0.897)

- Source: australian spinner steve o'keefe bowled the most overs by a bowler in an innings in 16 years , bowling 77 overs in india 's first innings in the ranchi test on sunday . o'keefe 's 77 overs are the second-most by a bowler in india in tests , behind haseeb ahsan 's 84 overs in 1961 . o'keefe took three wickets in the innings , conceding 199 runs .
- Reference: **o'keefe bowls most overs by a bowler in an innings in 16 yrs**
- HMM: o'keefe bowled the most overs by a bowler in an innings in 16 years
- HMM (no LM): australian spinner steve o'keefe bowled the most overs by a bowler in an innings
- Lead-10: australian spinner steve o'keefe bowled the most overs by a
- Lead-14: australian spinner steve o'keefe bowled the most overs by a bowler in an innings

**Test #6439** (HMM ROUGE-L F1 = 0.889)

- Source: royal challengers bangalore cricketer chris gayle became the first player to score 10,000 runs in t20 cricket after reaching the landmark against gujarat lions on tuesday . notably , gayle also holds the record for the highest individual score in t20 cricket as well as the record for the fastest century in the format .
- Reference: **chris gayle first player to score 10,000 runs in t20 cricket**
- HMM: chris gayle became the first player to score 10,000 runs in t20 cricket after
- HMM (no LM): royal challengers bangalore cricketer chris gayle became the first player to score 10,000 runs
- Lead-10: royal challengers bangalore cricketer chris gayle became the first player
- Lead-14: royal challengers bangalore cricketer chris gayle became the first player to score 10,000 runs

**Test #9066** (HMM ROUGE-L F1 = 0.889)

- Source: talking about her passion for acting , deepika padukone said , " i was n't a kid who practised acting in front of the mirror. " she added , " i was extremely shy and self-conscious growing up , but ... whenever i went to the theatre ... i sensed where i 'd be , on the screen. " deepika said films always felt familiar to her while adding , " i 'd just think , ' i belong here ' . "
- Reference: **was n't a kid who practised acting in front of mirror : deepika**
- HMM: i was n't a kid who practised acting in front of the mirror. "
- HMM (no LM): talking about her passion for acting , deepika padukone said , " i was
- Lead-10: talking about her passion for acting , deepika padukone said
- Lead-14: talking about her passion for acting , deepika padukone said , " i was

**Test #3174** (HMM ROUGE-L F1 = 0.880)

- Source: actress sunny leone and her husband have moved into a new bungalow in los angeles . it has been reported that sunny bought the house on the occasion of her 36th birthday . the bungalow , spread over an acre , has five bedrooms . sunny 's husband daniel weber said the artefacts in the house had been bought from italy and spain .
- Reference: **sunny leone , husband move into a new bungalow in los angeles**
- HMM: sunny leone and her husband have moved into a new bungalow in los angeles
- HMM (no LM): actress sunny leone and her husband have moved into a new bungalow in los
- Lead-10: actress sunny leone and her husband have moved into a
- Lead-14: actress sunny leone and her husband have moved into a new bungalow in los

## Worst

**Test #9821** (HMM ROUGE-L F1 = 0.000)

- Source: the uk will end the free movement of labour immediately after brexit and will make it mandatory for all eu nationals to show a passport to enter the country , according to leaked post-brexit immigration system plans . the plans also propose a temporary biometric residence permits system for all eu nationals coming into the uk for more than a few months .
- Reference: **eu nationals to require passport to enter uk : leaked docs**
- HMM: will end the free movement of labour immediately after brexit and will make it
- HMM (no LM): the uk will end the free movement of labour immediately after brexit and will
- Lead-10: the uk will end the free movement of labour immediately
- Lead-14: the uk will end the free movement of labour immediately after brexit and will

**Test #9806** (HMM ROUGE-L F1 = 0.000)

- Source: after facing criticism over ayush ministry 's booklet asking pregnant women to abstain from sex and meat , the government issued a clarification saying , " this was just a suggestion , not a prescription " . director in-charge of central council for research in yoga and naturopathy , dr ishwara acharya said , " non-veg should be avoided during pregnancy . never wrote sex must be avoided . "
- Reference: **govt clarifies its 'no meat , no sex during pregnancy ' advice**
- HMM: after facing criticism over ayush ministry 's booklet asking pregnant women to abstain from
- HMM (no LM): after facing criticism over ayush ministry 's booklet asking pregnant women to abstain from
- Lead-10: after facing criticism over ayush ministry 's booklet asking pregnant
- Lead-14: after facing criticism over ayush ministry 's booklet asking pregnant women to abstain from

**Test #9772** (HMM ROUGE-L F1 = 0.000)

- Source: south african women 's cricket team captain dane van niekerk on sunday became the first bowler across men 's and women 's odis to take four wickets without conceding a single run . niekerk registered figures of 3.2-3-0-4 , helping her side dismiss windies for 48 runs in the ongoing women 's world cup . two woman cricketers had earlier taken three wickets for no runs .
- Reference: **sa bowler first to take 4 wickets for no runs in odi history**
- HMM: south african women 's cricket team captain dane van niekerk on sunday became the
- HMM (no LM): south african women 's cricket team captain dane van niekerk on sunday became the
- Lead-10: south african women 's cricket team captain dane van niekerk
- Lead-14: south african women 's cricket team captain dane van niekerk on sunday became the

**Test #9762** (HMM ROUGE-L F1 = 0.000)

- Source: on the sidelines of a niti aayog meeting on sunday , chief ministers of four statesa karnataka , west bengal , kerala and andhra pradesha urged pm narendra modi to immediately resolve problems of delhi government . the cms on saturday tried to meet delhi cm arvind kejriwal in the midst of his protest at lieutenant governor anil baijal 's residence , but were denied permission .
- Reference: **4 cms urge pm modi to resolve problems between delhi cm , l-g**
- HMM: on the sidelines of a niti aayog meeting on sunday , chief ministers of
- HMM (no LM): on the sidelines of a niti aayog meeting on sunday , chief ministers of
- Lead-10: on the sidelines of a niti aayog meeting on sunday
- Lead-14: on the sidelines of a niti aayog meeting on sunday , chief ministers of

**Test #9760** (HMM ROUGE-L F1 = 0.000)

- Source: a texas-based physician has been charged for his role in a $ 240-million healthcare fraud and international money laundering scheme . the doctor allegedly administered costly chemotherapy and medications to patients based on false diagnosis . the co-conspirators purchased private jets , luxury cars including a maserati , branded clothing such as louis vuitton , and real estates in the us and mexico .
- Reference: **doctor gives fake cancer treatments ; buys jet , maserati**
- HMM: a texas-based physician has been charged for his role in a $ 240-million healthcare
- HMM (no LM): a texas-based physician has been charged for his role in a $ 240-million healthcare
- Lead-10: a texas-based physician has been charged for his role in
- Lead-14: a texas-based physician has been charged for his role in a $ 240-million healthcare

**Test #9743** (HMM ROUGE-L F1 = 0.000)

- Source: union minister kiren rijiju on tuesday said the government has undertaken construction of 73 roads of 'operational significance ' along indo-china border . out of the 73 roads , 46 are being constructed by the defence ministry and 27 by the home ministry . this comes while india and china are engaged in a standoff after china attempted to construct a road in doklam .
- Reference: **over 70 roads being built along india-china border**
- HMM: union minister kiren rijiju on tuesday said the government has undertaken construction of 73
- HMM (no LM): union minister kiren rijiju on tuesday said the government has undertaken construction of 73
- Lead-10: union minister kiren rijiju on tuesday said the government has
- Lead-14: union minister kiren rijiju on tuesday said the government has undertaken construction of 73

**Test #9718** (HMM ROUGE-L F1 = 0.000)

- Source: royal challengers bangalore suffered their second loss of the season , going down against the kings xi punjab by eight wickets on monday . batting first , the bengaluru-based side were restricted to148 , despite ab de villiers ' unbeaten 89 ( 46 ) . punjab chased down the target with 33 balls to spare , riding on south african opener hashim amla 's 58 ( 38 ) and skipper glenn maxwell 's 22-ball 43 .
- Reference: **rcb lose to kxip by 8 wickets despite de villiers ' 89 ( 46 )**
- HMM: challengers bangalore suffered their second loss of the season , going down against the
- HMM (no LM): royal challengers bangalore suffered their second loss of the season , going down against
- Lead-10: royal challengers bangalore suffered their second loss of the season
- Lead-14: royal challengers bangalore suffered their second loss of the season , going down against

## Random

**Test #663** (HMM ROUGE-L F1 = 0.640)

- Source: priyanka chopra and kareena kapoor will appear together on talk show 'koffee with karan ' , as per reports . the show 's host karan johar has reportedly invited them to shoot together for an episode in the second week of december , after priyanka 's wedding . reports further said the episode featuring them will mark the finale of the sixth season .
- Reference: **priyanka , kareena to appear together on koffee with karan 6 : report**
- HMM: priyanka chopra and kareena kapoor will appear together on talk show 'koffee with karan
- HMM (no LM): priyanka chopra and kareena kapoor will appear together on talk show 'koffee with karan
- Lead-10: priyanka chopra and kareena kapoor will appear together on talk
- Lead-14: priyanka chopra and kareena kapoor will appear together on talk show 'koffee with karan

**Test #4244** (HMM ROUGE-L F1 = 0.273)

- Source: after bjp accused tmc of killing party workers in west bengal , cm mamata banerjee said , " we are not a militant organisation like the bjp. " " they are creating fights not only among christians , muslims but also among hindus , " the cm added . she further accused the party of lynching people and evm tampering and asked people to be careful .
- Reference: **tmc not militant organisation like bjp : wb cm mamata**
- HMM: bjp accused tmc of killing party workers in west bengal , cm mamata banerjee
- HMM (no LM): after bjp accused tmc of killing party workers in west bengal , cm mamata
- Lead-10: after bjp accused tmc of killing party workers in west
- Lead-14: after bjp accused tmc of killing party workers in west bengal , cm mamata

**Test #6314** (HMM ROUGE-L F1 = 0.545)

- Source: former iraqi dictator saddam hussein was captured by us forces on december 13 , 2003 , after spending nine months on the run . the us in march 2003 led an invasion force into iraq to topple saddam 's government , which had controlled the country for more than 20 years . he was executed on december 30 , 2006 , at a joint iraqi-american military base .
- Reference: **iraqi dictator saddam hussein was captured 14 years ago**
- HMM: former iraqi dictator saddam hussein was captured by us forces on december 13 ,
- HMM (no LM): former iraqi dictator saddam hussein was captured by us forces on december 13 ,
- Lead-10: former iraqi dictator saddam hussein was captured by us forces
- Lead-14: former iraqi dictator saddam hussein was captured by us forces on december 13 ,

**Test #6894** (HMM ROUGE-L F1 = 0.167)

- Source: huawei business group ceo richard yu has admitted that some units of its p10 smartphone are slower than others as there 's a " serious shortage " of flash memory in the supply chain . yu noted that different p10 units shipped with different memory chips . this comes after users complained of data reading speeds as low as 250mb/s while other devices had 750mb/s.n
- Reference: **huawei claims its phones are 'slow ' due to memory shortage**
- HMM: huawei business group ceo richard yu has admitted that some units of its p10
- HMM (no LM): huawei business group ceo richard yu has admitted that some units of its p10
- Lead-10: huawei business group ceo richard yu has admitted that some
- Lead-14: huawei business group ceo richard yu has admitted that some units of its p10

**Test #7966** (HMM ROUGE-L F1 = 0.182)

- Source: responding to his rumoured ex-girlfriend nora fatehi saying 'who is angad ? ' on being asked to comment on his wedding with neha dhupia , angad bedi said , " i 'm nobody to comment on ... what others feel. " " all i want to look forward to is a good future in cinema , " he added . angad further said he wants to make time for his " loving wife " .
- Reference: **angad responds to rumoured ex nora asking 'who is angad ? '**
- HMM: is angad ? ' on being asked to comment on his wedding with neha
- HMM (no LM): responding to his rumoured ex-girlfriend nora fatehi saying 'who is angad ? ' on
- Lead-10: responding to his rumoured ex-girlfriend nora fatehi saying 'who is
- Lead-14: responding to his rumoured ex-girlfriend nora fatehi saying 'who is angad ? ' on

**Test #8381** (HMM ROUGE-L F1 = 0.385)

- Source: a matrimonial advertisement from a 37-year-old mysuru-based industrialist seeking a " non-feminist " bride has gone viral . the ad specifies he wants a bride " strictly " below 26 years of age who is a non-smoker , a good cook , has never been married before and has no kids . the industrialist claims he has export businesses , earns in eight figures and is a vedic scholar .
- Reference: **matrimony ad seeking 'non-feminist ' bride for crorepati goes viral**
- HMM: a matrimonial advertisement from a 37-year-old mysuru-based industrialist seeking a " non-feminist " bride
- HMM (no LM): a matrimonial advertisement from a 37-year-old mysuru-based industrialist seeking a " non-feminist " bride
- Lead-10: a matrimonial advertisement from a 37-year-old mysuru-based industrialist seeking a
- Lead-14: a matrimonial advertisement from a 37-year-old mysuru-based industrialist seeking a " non-feminist " bride
