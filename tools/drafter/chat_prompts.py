"""chat_prompts.py <out.jsonl>: 1,500 ordinary prompts from templates (a subject and a task, a program and a language, small sums), every fourth with thinking on."""
import json, random, sys
random.seed(7)
topics = """photosynthesis;black holes;the French Revolution;compound interest;how vaccines work;the water cycle;machine learning;the Roman Empire;climate change;plate tectonics;the human heart;quantum computing;inflation;the printing press;honeybees;volcanoes;the immune system;supply and demand;the Moon landing;DNA replication;electric cars;the stock market;sleep;coffee;the internet;jazz;chess;the Renaissance;antibiotics;solar power;the Cold War;neural networks;glaciers;the Silk Road;nuclear fusion;public speaking;time management;gardening;baking bread;marathon training;the Viking age;cryptography;recycling;the ocean floor;tea;the Olympic Games;earthquakes;rainbows;the speed of light;memory and learning;volunteering;remote work;the history of money;birds migrating;the Pythagorean theorem;prime numbers;probability;Shakespeare;democracy;urban planning;the brain;space stations;3D printing;vitamins;dinosaurs;the Great Wall of China;Ancient Egypt;the Industrial Revolution;wind turbines;the periodic table;gravity;evolution;language learning;meditation;budgeting;job interviews;writing a novel;photography;podcasts;rivers;forests;deserts;the Arctic;coral reefs;sharks;wolves;cats;dogs;horses;elephants;Sweden;Japan;Brazil;Kenya;Canada;India;Italy""".split(';')
tasks = [
 "Explain {t} to a ten-year-old.", "Explain {t} in simple terms.", "Write a short essay about {t}.",
 "Give me five interesting facts about {t}.", "What are the main pros and cons of {t}?",
 "Summarize the history of {t} in a few paragraphs.", "Write a short story that involves {t}.",
 "Write a poem about {t}.", "Write a blog post introduction about {t}.", "Make a table comparing three aspects of {t}.",
 "What are common misconceptions about {t}?", "Write a list of ten quiz questions about {t} with answers.",
 "How would you teach {t} in a one-hour lesson? Give a lesson plan.", "Write a dialogue between two friends discussing {t}.",
 "Describe {t} as if you were a tour guide.", "Write a product description for a book about {t}.",
 "Förklara {t} kort på svenska.", "Skriv en kort berättelse på svenska om {t}.",
 "What questions do scientists still have about {t}?", "Write an email to a colleague recommending a talk on {t}.",
]
langs = ["Python","JavaScript","TypeScript","C","C++","Rust","Go","Java","C#","SQL","Bash","Haskell"]
code = ["a function that checks whether a string is a palindrome","quicksort","binary search","a linked list with insert and delete",
 "a function that returns the n-th Fibonacci number","merge sort","a simple HTTP server","a CSV parser","a stack and a queue",
 "a function to count word frequencies in a text","Dijkstra's shortest path algorithm","a binary search tree","a LRU cache",
 "a function that validates an email address","matrix multiplication","a tic-tac-toe game","a function that flattens a nested list",
 "a rate limiter","a function to reverse words in a sentence","a simple calculator","breadth-first search on a graph",
 "a function to remove duplicates from an array","a JSON pretty printer","a thread-safe counter","a prime sieve",
 "a function that converts Roman numerals to integers","a min-heap","a function that finds anagrams in a list","a todo list class",
 "unit tests for a function that adds two numbers","a command line argument parser","a function to compute the median"]
codet = ["Write {c} in {l}.", "Implement {c} in {l} and explain how it works.", "Write {c} in {l} with comments.",
 "Show me how to write {c} in {l}.", "Write {c} in {l}. Keep it short."]
misc = ["What is {a} times {b}?","Solve for x: {a}x + {b} = {c}. Show your steps.","Convert {a} degrees Celsius to Fahrenheit.",
 "Is {a} a prime number? Explain.","What is the sum of the integers from 1 to {a}?"]
out = []
for t in topics:
    for k in random.sample(tasks, 12): out.append(k.format(t=t))
for c in code:
    for l in random.sample(langs, 6): out.append(random.choice(codet).format(c=c, l=l))
for i in range(150):
    out.append(random.choice(misc).format(a=random.randint(3, 999), b=random.randint(2, 99), c=random.randint(1, 999)))
random.shuffle(out)
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    for i, p in enumerate(out): f.write(json.dumps({"p": p, "think": i % 4 == 0}) + "\n")
print(len(out))
