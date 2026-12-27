## What is Nextext for?

Nextext writes down what is said in audio and video files. If you want, it also
translates the text, describes the pictures of a video, summarises and analyses.
AI models produce the results.

## First steps

1. Drag your files onto the field **Upload audio/video files**, or click it and
   choose them.
2. Under **Task**, choose whether Nextext only writes down the speech or also
   translates it.
3. Switch on the analyses you need.
4. Click **Run**. Every file becomes a job of its own and appears further down
   under **Jobs**.
5. When a job is done, open it with the arrow (**Show results**).

## Uploading files

- The field says which formats are possible. The app refuses files that are too
  large.
- Keep the page open while the button says **Submitting…**. After that you can
  close it: the jobs go on.
- The files stay selected after the start. Click **Clear all** before you add new
  ones, or the old ones run again.

## Task and languages

| Field | Meaning |
|---|---|
| **Transcribe** | Writes down the speech in its original language |
| **Transcribe & translate** | Also translates the text; both stand side by side |
| **Source language (data)** | The language of the recording. With **Detect language**, Nextext works it out itself. |
| **Target language (translate)** | The language of the translation. It only counts when you translate. If it is the same as the source language, there is no translation. |

If you know the language of the recording, choose it. This helps with recordings
that are short or hard to understand.

## Additional analyses

A click switches an analysis on or off. Each one makes the processing take
longer.

| Analysis | What it gives you |
|---|---|
| **Detect speakers** | Tells the voices apart and numbers them (`Speaker 1`, `Speaker 2`). It does not know names. It is already on. |
| **Keyframes** | Single pictures from a video, usually with a short description |
| **Faces** | Which faces can be seen in a video and when, also without names. The button is missing if your administrators have not switched the function on. |
| **Word analysis** | Frequent words, a word cloud, and names, places and other entities |
| **Hate speech** | Passages in which someone degrades people for the group they belong to. Quotes and reports about hate should not be flagged. |
| **Summary** | A short text about the content. With **Keyframes**, it also covers what can be seen. |

When you translate, **Word analysis** and **Summary** are based on the translated
text, **Hate speech** on the original.

## Jobs and their status

The newest jobs are at the top. Below the bar you see how far a job is.

| What it says | Meaning |
|---|---|
| **Waiting…** | Other jobs come first. |
| A step with a percentage | The job is running. |
| **Done** | The results are there. |
| “Skipped” with a reason | There was nothing to write down. Pictures and faces of a video may still be there. |
| A red warning sign with a reason | The job has failed. |

The bin icon of a job (**Remove**) deletes it at once and without asking, even
while it is running. With the bin above the list (**Clear jobs**) you delete all
jobs or only the finished ones, including those that failed; the app asks first.
The uploaded file and all results go with the job.

## Viewing results

A tab only appears when there is something in it:

| Tab | Content |
|---|---|
| **Transcript** | The text with times and, depending on the job, speakers and the translation |
| **Visual context** | What the video showed at certain moments |
| **Faces** | A picture per person or face, and the moments at which it can be seen |
| **Summary** | The summary |
| **Words**, **Word Cloud** | The most frequent words as a list and as a picture |
| **Entities** | Names, places and the like, with how often they occur |
| **Hate Speech** | Flagged passages with a category, how certain the assessment is, and a reason |

## Playing the recording

1. In the result, click the play icon (**Open player**) or a time in the tab
   **Transcript**, **Visual context** or **Faces**. With a time, the recording
   jumps to that point.
2. Read along: the current passage is highlighted, and the text moves with it.
   When you scroll yourself, it stops moving. A click on a time starts it again.
3. Close the player with the cross or the Esc key.

## Downloading results

- The download icon with an arrow next to the tabs (**Download results**) opens a
  menu with all downloads of the job. It is the same on every tab.
- **All results (ZIP)** saves all results of this job. The PDF report is not
  part of it.
- **PDF report** puts all results of the job into one PDF. You choose the title
  and the sections. **Faces** are included only if you select that section. If
  you entered a case reference under **Purpose**, it is printed on every page.
- Under **Single results** you save one result, for example the transcript as a
  table or as text. Click the format you want in its line.
- Above the job list you find **Download all jobs**. **Full batch (ZIP)** holds
  the results of all finished jobs, **Combined JSONL (Document Intelligence)**
  their transcripts in one file for importing into Document Intelligence.
  **PDF reports (ZIP)** holds one PDF report for each finished job. You choose
  the title and the sections once for all of them. If a file has no result for
  any of the sections, its report shows only the key data and the status of the
  analyses.

## Stating a purpose

In the header at the top, you state what you are using the app for:

1. Click **No purpose stated** or **Purpose required**.
2. Enter a **Case reference**, a **Reason**, or both.
3. Click **Save**.

The purpose applies to everything you do in Nextext from then on and is recorded
with it. A job keeps the purpose that was stated when it started. So change it
before you start files that belong to something else. While the header says
**Purpose required**, the app asks for it as soon as an action needs one.

## Good to know

- Check the results against the recording before you rely on them. The AI models
  mishear things, for example names, numbers and dialects. Speakers, faces and
  flagged passages can be wrong too.
- If the tab **Hate Speech** is missing although you chose the analysis, nothing
  was flagged. That does not prove there is none.
- Nextext is not an archive. Jobs stay until you delete them or the service
  restarts, for example for an update. Download what you want to keep.
- Delete jobs you no longer need.

## When something does not work

| What you see | What you can do |
|---|---|
| **Run** cannot be clicked | No file is selected, or a file is too large. |
| “File could not be decoded” | Check whether the file plays on your computer, or convert it to another format. |
| “A model service (inference) was not available.” | Start the file again later. |
| “This file can’t be played in the browser.” | Play your original file on your computer. The results are not affected. |
| “Your sign-in has expired.” | Reload the page and sign in. Your jobs are still there. |
| Your jobs have disappeared | The service was restarted. Start the files again. |

If you are stuck, contact support. You find the contact on the portal's start
page under **Report a problem**. **Apps** at the top left takes you there.
