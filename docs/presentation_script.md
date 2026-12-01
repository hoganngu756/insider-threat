# Presentation Script

Voice-over script for the recorded presentation. It runs about 1,280 words, roughly 9 minutes at a normal speaking pace, under the 10 minute limit. Each person reads one continuous block of slides.

| Speaker | Slides | Time (min) |
| --- | --- | --- |
| Hogan | 1 to 4 | 1.8 |
| Alec | 5 to 7 | 2.2 |
| Sheheryar | 8 to 10 | 2.4 |
| Saul | 11 to 13 | 2.5 |

## Hogan (slides 1 to 4)

### Slide 1. Title

Hi, we're presenting an AI-based detection system for insider threats for our CS 6301 class.

### Slide 2. The Problem

Insider threats come from people within your company (employees or contractors) who misuse the access they already have. They may do it on purpose or by mistake. Think moving data outside the company, or using someone's credentials for things they shouldn't. The hardest thing with insider threats is that these people already have valid access, so their actions look like normal work. They're also very costly. According to IBM's 2024 breach report, the average malicious insider breach costs $4.99 million, the most expensive breach category. And it takes about 287 days on average to find and stop one.

### Slide 3. Our Solution

Our system has five parts. First, rule-based detection catches known threat behaviors, like repeated login failures and bulk downloads. Then an Isolation Forest model finds unusual activity that the rules don't already cover. These two get combined into a risk score that shows how severe each potential threat is. The generative AI module then writes a summary of each incident and recommends next steps. Finally, a dashboard lets you see everything at once.

### Slide 4. System Architecture

Here's the data flow of the entire system. Login and file events come in from the log export. Feature engineering turns them into daily features for each employee. The detection engine runs the rules and the machine learning model. Then risk scoring combines them, the AI explains each incident, and the dashboard shows the results. Everything is saved to a SQLite database, and one script, main.py, runs all of these stages.

## Alec (slides 5 to 7)

### Slide 5. The Data

We have a synthetic log file for 120 users across 13 weeks (August 3rd through November 1st). It's just as messy as a real export would be. The timestamps show up in different formats, and the same user can show up as an email address in one row and a first and last name in another. So the first step cleans all of this into one format and removes duplicate and bad rows. That takes us from about 113,000 raw rows down to about 110,000 clean rows.

### Slide 6. Injected Attack Scenarios

We created six attack scenarios. Four were by someone outside the organization. Credential stuffing was the same IP trying about 300 logins across 80 accounts overnight. Brute force was about 250 failed attempts on one account within 25 minutes. In the account takeover, an outside attacker logged in from another country on a device they'd never used, then downloaded about 270 sensitive files. The two-country login was a login from home, then another from a second country 35 minutes later. The other two were insiders. One employee took other teams' sensitive files at night for two weeks. Another downloaded around 150 restricted files in one evening and copied them onto a USB drive. We also made three harmless look-alikes (a business trip, a quarter-end audit and a laptop replacement) to see if our system would raise a false alarm.

### Slide 7. Rule-Based Detection

The first layer has six rules, and each one has a specific trigger. For example, brute force fires after 10 or more failed logins in 30 minutes. Impossible travel fires when two logins would need a speed over 900 kilometers per hour to be executed within an hour. All six rules raised 111 flags, but 79 of them came from the one credential stuffing attack, which hit 79 different accounts. So the chart shows how many accounts an attack affected, not how often attacks happen. Rules are easy to explain, but they only catch the patterns we thought of in advance. That's why we added ML.

## Sheheryar (slides 8 to 10)

### Slide 8. ML Anomaly Detection

The ML layer looks at every employee on a daily basis. Alec built 12 behavioral features, like failed logins, off-hours logins (before 7 AM or 7 PM and later), devices and countries used, and data sent out by USB, cloud or external email. The model is an Isolation Forest. It's unsupervised, so it doesn't need labeled attacks. Instead, it learns what normal behavior looks like and gives each employee-day an anomaly score, where higher means more unusual. Contamination was set at 2 percent, so it flags about the top 2 percent most unusual employee-days. Out of 7,603 employee-days, 153 were flagged. A flag doesn't mean malicious, just unusual.

### Slide 9. Risk Scoring

The risk score turns all of these behaviors into a single number from 0 to 100. Each behavior adds points. Ten or more failed logins is 25 points, logins from two or more countries is 20, and an ML flag is 15. The maximum is 100. Rules also set a minimum score. A Medium rule hit means at least 40, and a High rule hit means at least 70, so a severe rule hit is never buried. A score of 70 and above is High, 40 through 69 is Medium, and below 40 is Low.

### Slide 10. AI Investigation

For every incident, a generative AI model writes an investigation report. It uses the incident details, the rules that triggered, the ML results and the risk score. Here's the report for incident 119, which is Tyler Okafor's account on September 22nd. It got a High rating with a score of 80. The evidence showed 249 failed logins out of 254 attempts, from three devices and two countries, and our brute force rule fired. The model labeled it possible credential guessing. It recommended reviewing the login logs, comparing the devices and IP addresses, and possibly locking the account until someone can investigate. One design choice matters here. All the facts and numbers come from our code, not the model. The model only picks a scenario the evidence supports and writes the next steps, so it can't make things up.

## Saul (slides 11 to 13)

### Slide 11. Storage and Dashboard

My role was storage, the pipeline and the dashboard. The whole project runs with one command, python main.py. It runs each stage in order and stores the results in a SQLite database, one table per stage, all linked by employee ID and date. If any stage fails, the rest of the pipeline keeps going. That really helped, since we were all building our parts at the same time. On top of the tables, I created views that get imported into Power BI. The dashboard shows 157 incidents (11 High, 85 Medium and 61 Low). Credential stuffing generates most of them. Kofi Lee has the highest overall risk score, which lines up with the slow data theft scenario. The table at the bottom is ordered by risk, so an analyst can start at the top.

### Slide 12. Results

So here's how we did. All six injected attacks became incidents. Five of them were rated High, including the account takeover at 100 and the brute force attack at 80. The credential stuffing hit 79 accounts, and those were rated Medium, since each account only saw a few login attempts. The look-alikes were harder. All three of them were flagged. The laptop refresh scored a 0 and the business trip scored Medium. But the quarter-end audit scored High, which is clearly our best candidate for a false alarm. The ML model also flagged 60 days that no rule caught. Those all scored Low, and I think most of them are normal variation.

### Slide 13. Challenges, Future Directions, and How We Used AI

We ran into some issues. The export had a lot of errors, so we had to clean it before any of the rules worked. Most of our flags came from one credential stuffing attack, which skewed the numbers. Even legitimate events, like the audit, could still look suspicious. And we had to agree early on shared keys (employee ID and date) across the four modules. Next, we'd test with public or real insider threat data, ingest logs in near real time instead of daily batches, and adjust the thresholds so fewer false alarms happen. We also used Claude Code to help us write and review the code. Thanks for watching.
