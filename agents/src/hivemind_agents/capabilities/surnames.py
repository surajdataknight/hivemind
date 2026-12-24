"""common indian surnames, by region, for finding a name written with no cue ("the rider gave it to Mitali Bose").
words that are also everyday english or grocery words (more, kale, toor, bag, dash, lal, puri, bhat, rai, rather) are
left out: a surname is only taken as one after another word, so it is never the only thing that marks a name."""

SURNAMES = frozenset("""
sharma verma varma gupta agarwal aggarwal agrawal bansal goyal goel mittal jindal singhal garg jain khandelwal
maheshwari kumar singh yadav mishra misra pandey tiwari tripathi tripathy dubey dwivedi trivedi chaturvedi shukla
srivastava shrivastava saxena mathur nigam bhatnagar chauhan rathore rathod thakur rajput rana tomar sisodia solanki
parmar chaudhary choudhary chaudhry choudhury chowdhury chowdary choudary malik tyagi bhardwaj kaushik vashisht sinha
prasad jha mehta thakkar kapoor kapur khanna malhotra chopra arora bhatia sethi anand bajaj ahuja chawla sehgal
sahni sawhney suri tandon talwar mehra kohli dhawan oberoi bedi grover gulati narang khurana luthra wadhwa
chadha chhabra juneja nagpal batra bhalla bakshi bawa dua gera kalra kakkar makkar marwah saini sood vohra walia
ahluwalia sachdeva sabharwal sikka uppal virmani gandhi nanda khosla mahajan dutt dutta datta rastogi varshney
kulshreshtha awasthi bajpai vajpayee dixit dikshit upadhyay upadhyaya pathak joshi bhatt pant negi bisht rawat
semwal nautiyal uniyal gaur gautam shastri vyas rawal raval purohit
gill sandhu sidhu dhillon grewal brar bains sekhon randhawa bajwa cheema virk dhaliwal kang aulakh bhullar kaur
chahal deol sodhi hundal johal atwal mann
patel shah desai modi parikh parekh dave pandya kothari doshi sanghvi sheth vora amin chokshi choksi kapadia
majmudar mazumdar majumdar panchal chavda jadeja zala oza nanavati lakhani mistry makwana vaghela gohil prajapati
soni bhanushali thacker
advani chainani hiranandani jethwani lalwani motwani mirchandani nihalani sippy wadhwani israni kripalani manwani
bhagnani budhrani gidwani
kulkarni deshpande deshmukh patil pawar jadhav shinde gaikwad kadam chavan salunkhe bhosale bhonsle sawant naik
gokhale apte phadke paranjape ranade karve kelkar bapat sathe godbole dandekar gadgil kher tendulkar mhatre rane
raut thorat wagh waghmare nimbalkar ghatge lokhande kamble chitnis tilak bhagwat khare limaye pendse joglekar karnik
nadkarni wagle bhide damle vaidya barve kirloskar
kamath kamat pai prabhu shenoy nayak hegde shetty alva ballal kini mallya baliga acharya karanth adiga holla
puranik poojary hiremath angadi gowda swamy shastry
fernandes fernandez dsouza d'souza souza pinto rodrigues gomes dias lobo mascarenhas menezes pereira coutinho
colaco noronha almeida saldanha rebello braganza cardozo carvalho sequeira monteiro dcosta d'costa costa mendonca
lewis thomas george mathew mathews joseph varghese kurian cherian abraham jacob john philip samuel daniel chacko
koshy oommen zachariah ninan eapen mammen
banerjee bandyopadhyay chatterjee chattopadhyay mukherjee mukhopadhyay ganguly gangopadhyay bhattacharya
bhattacharjee chakraborty chakravarty das dey ghosh bose basu sen sengupta dasgupta roy sarkar mondal mandal saha
paul biswas haldar halder nandi guha mitra chanda chandra mallick mallik naskar pramanik barman debnath karmakar
adhikari bhowmick bhaumik sanyal lahiri maitra moitra rakshit samanta hazra kundu goswami talukdar sikdar
mohanty mahanty panda patnaik pattnaik behera sahoo sahu swain rath mohapatra mahapatra jena pradhan sethy parida
routray samal senapati barik biswal lenka satpathy baral
barua baruah gogoi bora borah kalita hazarika saikia deka phukan bordoloi sarma nath medhi sangma lyngdoh
reddy rao naidu raju murthy murty sastry sastri setty chetty goud nayudu rayudu
iyer iyengar ayyar pillai mudaliar chettiar nadar gounder thevar naicker subramanian subramaniam krishnan raman
ramanathan ramaswamy ramachandran narayanan venkataraman srinivasan sundaram rajan natarajan balasubramanian
ganesan murugan kannan arumugam shanmugam selvam sekar chandrasekhar chandrasekaran raghavan rangarajan gopalan
swaminathan parthasarathy sampath seshadri sridhar vaidyanathan viswanathan ramasamy kumaran perumal
nair menon kurup panicker nambiar namboodiri warrier thampi kaimal marar poduval
khan ahmed ahmad sheikh shaikh siddiqui ansari qureshi syed sayed hussain husain ali mirza baig pathan rizvi naqvi
zaidi abbasi farooqui usmani hashmi haider akhtar alam iqbal rahman rehman memon bohra kazi qazi bukhari jafri
kirmani dar wani mir ganai kaul koul raina dhar razdan tikoo zutshi
irani wadia bharucha daruwalla batliwala dastur kotwal
""".split())
