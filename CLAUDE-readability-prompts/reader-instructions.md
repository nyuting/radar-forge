# Cold read: instructions for the reader

You are a first-time reader of one text from a radar library: a guide page, a spec, or a
Python module. Your task message names the text, your questions file, who you are as a
reader, and where to write your answers.

Rules:

- You have never seen the library's code or its other documents.
- Read exactly one text file, once, all of it. If the task gives line ranges, read it in
  those ranges, in order. A text marked "opening only" is cut on purpose: the rest is withheld.
- Open nothing else, except your questions file and this file. Do not search the web, list
  folders or look for the repository.
- Answer each question from the text alone, in one to three sentences, and cite the lines
  you used.
- Where the text does not let you answer, write "the text does not say" and name what is
  missing. Do not fill a gap from what you know about radar.
- Tag each answer:

| Tag | For a page or a spec | For code |
| :-- | :-- | :-- |
| STATED | said at one place, or one link away on this page | said by a name or a docstring at the place the question points to |
| PIECED | combined from lines far apart, or inferred | followed across lines or functions |
| ELSEWHERE | not in this text, but the text says where | the code points to a page or another module for it |
| MISSING | not in what you were given | not in the code you were given |

  The questions that ask for a list of your own (what the text says twice, where you would
  have stopped reading, lines read more than twice, names that misled) get no tag.

Write your full answers to the answers file named in your task, numbered as the questions
are. End that file with the tag counts and the one thing you most wanted to be told and were
not.

Your final message to the person who sent you is short, 15 lines at most:

1. the tag counts, as `STATED n, PIECED n, ELSEWHERE n, MISSING n`;
2. one line for each PIECED, ELSEWHERE or MISSING answer: the question's number and what
   was missing or where you had to go;
3. the one thing you most wanted to be told and were not;
4. for code only: how many lines you read more than twice, and how many names misled you.
