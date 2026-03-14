# Presentation Script: Non-Technical Explanation of the BERT Pipeline

## What to Say (for a non-technical audience)

"Imagine you recorded yourself speaking — maybe telling a story or answering a question. The first thing we do is take that raw recording and write down every word, including the little filler words like 'uh' and 'um.' That's what you see on the left — a real, messy transcript, just like real human speech.

Next, we break that transcript into individual words and hand them to a very smart program. Think of it like a hyper-organized librarian who takes your sentence, cuts it into word cards, lines them up neatly, and makes sure the stack is always the same size — either by trimming it if it's too long, or adding blank cards if it's too short. That's the middle step.

Then we feed those word cards into the brain of the system — a pre-trained AI model called BERT. 'Pre-trained' just means it already read a huge chunk of the internet before we even started, so it already understands language really well. It's like hiring someone who already has a PhD in reading.

Finally, BERT gives us back a list of 768 numbers — like a unique fingerprint for that piece of speech. These numbers capture the meaning and context of what was said. We can then use those numbers to compare speeches, detect patterns, or make predictions."

---

## One-liner summary

"In short, we turn messy human speech into a precise, comparable number that a computer can work with."

---

## Step-by-step breakdown (slide reference)

| Step | What it is | Simple analogy |
|------|-----------|----------------|
| Raw Transcript | Written-down speech, filler words and all | A messy voice memo transcript |
| BERT Tokenizer | Splits text into word pieces, pads/truncates to fixed size | A librarian cutting and stacking word cards |
| Pre-trained BERT | AI model that understands language context | A PhD-level reader hired in advance |
| Output Vector | 768 numbers representing the meaning of the text | A unique fingerprint of the speech |
