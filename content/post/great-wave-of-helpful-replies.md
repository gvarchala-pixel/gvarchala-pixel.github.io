---
title: "The Great Wave of Helpful Replies"
date: 2026-12-30T09:00:00-06:00
subtitle: "I asked a yes or no question. The answer was in there somewhere."
layout: post
tags: ["AI", "agents", "cognitive-load", "developer-tools", "open-source"]
categories: ["general"]
description: "AI agents bury short answers under long replies. I measured it on one of my own sessions, then built Bodha, a small open source tool for the part I cared about most: still understanding my own code."
thumbnail: img/cognitive-overload/great-wave.jpg
---

![A great wave made of AI reply text curls over a small boat. The person in it asks "Is the PR raised?" while the answer, "No", sits on a tiny mountain far away.](/img/cognitive-overload/great-wave.jpg)
*The wave is made of real replies from one of my Claude Code sessions.*

I asked Claude one thing: is the PR raised?

The answer was "No." It came with 63 more words.

![A receipt from "The Agent Cafe". Ordered: "Is the PR raised?" Delivered: a 6 word answer plus 63 words of status, progress, plans and a question. Paid with: attention.](/img/cognitive-overload/receipt.jpg)

Nothing on that receipt is wrong. Some of it is even useful. That is why it is tiring: I can't skip any of it.

## I counted

I took 59 turns from the session where I built my last project and counted the words.

![Chart of 59 turns. Short orange bars above the line show what I typed. Long blue bars below show what came back.](/img/cognitive-overload/words-per-turn.png)

I typed 10 words at a time. I got back 96. That was with a rule telling it to stay under about 120 words. It broke the rule 23 times.

It also wanders. I said "raise a new pr". It raised the PR, then ended by asking how I catch failing models at my day job.

This is one session with one agent, not a study. But the pull toward length is known: when models are trained on human ratings, [much of the gain in score](https://arxiv.org/abs/2310.03716) can come from simply writing longer answers.

## Why it wears us out

We can hold [about four things](https://doi.org/10.1017/S0140525X01003922) in mind at once. A reply with a status, a caveat, a plan and a question has already filled every seat. Your own thought is left standing.

Worse, it feels like progress. Two studies from this year stayed with me:

- **We understand less of what we prompt.** [35 people](https://arxiv.org/abs/2611.24216) hunted for bugs planted in code. They found 11% more in code they wrote themselves than in code they had generated, and did it 20% faster.
- **Explanations can make it worse.** With [86 programmers](https://arxiv.org/abs/2607.08885), AI explanations gave no overall benefit when judging AI-written checks. Poor explanations made people less accurate and more confident.

That was me. I felt productive, and I could not explain my own code.

## So I built Bodha

*Bodha* is Sanskrit for understanding. It is a small, free, open source skill for coding agents. When the agent finishes a piece of work, Bodha has it save one short record in your repo:

- a small picture of what changed and what it connects to
- one plain sentence for each part, saying why it exists
- a link from each sentence to the exact lines

A line from a real record looks like this:

> [bodha.py:549-573] Stamping saves a short fingerprint of the lines each link points to.

That fingerprint is the point. A chat reply scrolls away. An old note quietly lies. Run Bodha's check after the code changes, and it tells you which notes are out of date.

## Does it work?

**The checking part: yes.** I tested it on 774 real commits from public GitHub repos, 313 of them written with Claude.

![Bar chart. A plain link to a line pointed at changed code without warning 54.2% of the time. A Bodha link did so 0.3% of the time.](/img/cognitive-overload/silent-links.png)

It caught 99% of links whose code had been edited, and wrongly flagged 5% of links whose code had not. The [full results](https://github.com/AletheiaBB/bodha/blob/main/eval/results.md) are in the repo, with the scripts to rerun them.

**The understanding part: I don't know yet.** Nobody has measured whether these records help a person understand code. I planned a test with 15 developers and could not find 15 developers. I started one with simulated developers and never finished it. It would not have settled much anyway, since an AI can work out the code without the explanation.

So the notes will tell you when they go stale. I can't promise yet that they make you smarter.

## Try it, and tell me

```bash
git clone https://github.com/AletheiaBB/bodha
mkdir -p your-project/.claude/skills
cp -R bodha/skills/bodha your-project/.claude/skills/
```

Finish a piece of work, then say "write a bodha record". Other agents work too. Put the folder wherever yours keeps its skills.

A week later, open the record and see if you can explain your own code. Tell me in the comments either way. "It didn't help" is a useful answer.

It is also only three words. It can be done.

**[github.com/AletheiaBB/bodha](https://github.com/AletheiaBB/bodha)**
