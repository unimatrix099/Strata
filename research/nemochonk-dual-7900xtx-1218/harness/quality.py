#!/usr/bin/env python3
"""quality.py LABEL : 30 short questions with known answers, greedy, reasoning off; score = answers containing the expected string."""
import json,sys,os,urllib.request,re
port=os.environ.get('PORT','8090'); label=sys.argv[1]
Q=[("What is 17*23? Reply with the number only.","391"),("What is 144 divided by 12? Number only.","12"),("What is the square root of 2025? Number only.","45"),
("What is 2 to the power of 16? Number only.","65536"),("What is 1001 - 387? Number only.","614"),("What is 15% of 240? Number only.","36"),
("What is the capital of Australia? One word.","Canberra"),("Which planet is known as the Red Planet? One word.","Mars"),("Who wrote 'Pride and Prejudice'? Name only.","Austen"),
("What is the chemical symbol for gold? Symbol only.","Au"),("In which year did World War II end? Year only.","1945"),("What is the largest ocean on Earth? One word.","Pacific"),
("How many sides does a hexagon have? Number only.","6"),("What is the boiling point of water at sea level in Celsius? Number only.","100"),("What is the smallest prime number greater than 50? Number only.","53"),
("What does this Python print? print(sum(range(1,11)))  Reply with the output only.","55"),("What does this Python print? print(len('strawberry'))  Output only.","10"),("What does this Python print? print(sorted([3,1,2])[::-1][0])  Output only.","3"),
("What does this Python print? print('abc'.upper()[1])  Output only.","B"),("What does this Python print? print(7//2 + 7%2)  Output only.","4"),
("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no.","yes"),("Tom is taller than Ann. Ann is taller than Bob. Who is the shortest? Name only.","Bob"),
("A train travels 180 km in 2 hours. What is its speed in km/h? Number only.","90"),("How many letters 'r' are in the word 'strawberry'? Number only.","3"),
("What is the next number in the sequence 2, 6, 12, 20, 30? Number only.","42"),("Translate 'good morning' to French. Two words only.","bonjour"),
("What is the derivative of x^3 with respect to x? Expression only.","3x"),("What is the hexadecimal representation of decimal 255? Answer only.","FF"),
("How many days are in a leap year? Number only.","366"),("What is the plural of 'mouse' (the animal)? One word.","mice")]
ok=0; out=[]
for q,a in Q:
    body={"messages":[{"role":"user","content":q}],"max_tokens":48,"temperature":0,"reasoning_effort":"none"}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t=json.load(urllib.request.urlopen(r,timeout=300))['choices'][0]['message']['content']
    good=a.lower() in t.lower().replace('²','^2'); ok+=good; out.append({'q':q,'expect':a,'got':t,'ok':good})
    if not good: print("MISS:",q,"->",repr(t[:80]))
print(f"QUALITY {label}: {ok}/{len(Q)}"); json.dump(out,open(f'runs/quality-{label}.json','w'),indent=1)
