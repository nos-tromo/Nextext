## Wofür ist Nextext?

Nextext schreibt Audio- und Videodateien mit. Auf Wunsch übersetzt es den Text,
beschreibt die Bilder eines Videos, fasst zusammen und wertet aus. Die
Ergebnisse erstellen KI-Modelle.

## Erste Schritte

1. Ziehen Sie Ihre Dateien in das Feld **Audio- oder Videodateien hochladen**,
   oder klicken Sie darauf und wählen Sie sie aus.
2. Wählen Sie unter **Aufgabe**, ob Nextext nur mitschreiben oder auch übersetzen
   soll.
3. Schalten Sie die Auswertungen ein, die Sie brauchen.
4. Klicken Sie auf **Starten**. Jede Datei wird ein eigener Auftrag und erscheint
   weiter unten unter **Aufträge**.
5. Ist ein Auftrag fertig, öffnen Sie ihn mit dem Pfeil (**Ergebnisse
   anzeigen**).

## Dateien hochladen

- Welche Formate möglich sind, steht im Feld. Zu große Dateien lehnt die App ab.
- Lassen Sie die Seite offen, solange auf dem Knopf **Wird übermittelt…** steht.
  Danach können Sie sie schließen: Die Aufträge laufen weiter.
- Nach dem Start bleiben die Dateien ausgewählt. Klicken Sie auf **Alle
  entfernen**, bevor Sie neue hinzufügen, sonst laufen die alten noch einmal.

## Aufgabe und Sprachen

| Feld | Bedeutung |
|---|---|
| **Transkribieren** | schreibt das Gesprochene in der Originalsprache mit |
| **Transkribieren & Übersetzen** | übersetzt den Text zusätzlich; beide stehen nebeneinander |
| **Ausgangssprache (Daten)** | die Sprache der Aufnahme. Steht hier **Sprache erkennen**, bestimmt Nextext sie selbst. |
| **Zielsprache (Übersetzung)** | die Sprache der Übersetzung. Sie zählt nur, wenn übersetzt wird. Ist sie gleich der Ausgangssprache, entfällt die Übersetzung. |

Kennen Sie die Sprache der Aufnahme, wählen Sie sie aus. Das hilft bei kurzen
oder schlecht verständlichen Aufnahmen.

## Zusätzliche Auswertungen

Ein Klick schaltet eine Auswertung ein oder aus. Jede verlängert die
Bearbeitung.

| Auswertung | Was sie liefert |
|---|---|
| **Sprechererkennung** | trennt die Stimmen und nummeriert sie (`Speaker 1`, `Speaker 2`). Namen kennt sie nicht. Sie ist schon eingeschaltet. |
| **Keyframes** | Einzelbilder aus einem Video, in der Regel mit einer kurzen Beschreibung |
| **Gesichter** | welche Gesichter in einem Video wann zu sehen sind, ebenfalls ohne Namen. Der Knopf fehlt, wenn die Administration die Funktion nicht eingeschaltet hat. |
| **Wortanalyse** | häufige Wörter, eine Wörterwolke sowie Namen, Orte und andere Entitäten |
| **Hatespeech** | Stellen, an denen jemand Menschen wegen ihrer Gruppenzugehörigkeit abwertet. Zitate und Berichte über Hass sollen nicht markiert werden. |
| **Zusammenfassung** | ein kurzer Text über den Inhalt. Mit **Keyframes** fließt auch ein, was zu sehen ist. |

Bei einer Übersetzung beruhen **Wortanalyse** und **Zusammenfassung** auf dem
übersetzten Text, **Hatespeech** auf dem Original.

## Aufträge und Status

Die neuesten Aufträge stehen oben. Unter dem Balken sehen Sie, wie weit ein
Auftrag ist. Die Namen der Arbeitsschritte erscheinen auf Englisch.

| Was dort steht | Bedeutung |
|---|---|
| **Wartet…** | Andere Aufträge sind vorher dran. |
| ein Arbeitsschritt mit Prozentzahl | Der Auftrag läuft. |
| **Fertig** | Die Ergebnisse sind da. |
| „Übersprungen“ mit Grund | Es gab nichts mitzuschreiben. Bilder und Gesichter eines Videos können trotzdem vorliegen. |
| ein rotes Warnzeichen mit Grund | Der Auftrag ist fehlgeschlagen. |

Das Papierkorbsymbol eines Auftrags (**Entfernen**) löscht ihn sofort und ohne
Rückfrage, auch wenn er noch läuft. Mit dem Papierkorb über der Liste
(**Aufträge löschen**) löschen Sie nach einer Rückfrage alle Aufträge oder nur
die beendeten, auch die fehlgeschlagenen. Mit einem Auftrag verschwinden die
hochgeladene Datei und alle Ergebnisse.

## Ergebnisse ansehen

Ein Reiter erscheint nur, wenn es dazu etwas gibt:

| Reiter | Inhalt |
|---|---|
| **Transkript** | der Text mit Zeiten, je nach Auftrag mit Sprecher und Übersetzung |
| **Visueller Kontext** | was das Video zu einzelnen Zeitpunkten zeigte |
| **Gesichter** | ein Bild je Person oder Gesicht und die Zeitpunkte, an denen es zu sehen ist |
| **Zusammenfassung** | die Zusammenfassung |
| **Wörter**, **Wörterwolke** | die häufigsten Wörter als Liste und als Bild |
| **Entitäten** | Namen, Orte und Ähnliches mit ihrer Häufigkeit |
| **Hatespeech** | markierte Stellen mit Kategorie, Sicherheit der Einschätzung und Begründung |

## Aufnahme abspielen

1. Klicken Sie im Ergebnis auf das Abspielsymbol (**Player öffnen**) oder auf eine
   Zeit im Reiter **Transkript**, **Visueller Kontext** oder **Gesichter**. Bei
   einer Zeit springt die Aufnahme an diese Stelle.
2. Lesen Sie mit: Die laufende Stelle ist hervorgehoben, und der Text rückt mit.
   Blättern Sie selbst, hält das Mitrücken an. Ein Klick auf eine Zeit setzt es
   fort.
3. Schließen Sie den Player mit dem Kreuz oder der Esc-Taste.

## Ergebnisse herunterladen

- Das Downloadsymbol mit Pfeil neben den Reitern lädt den offenen Reiter herunter,
  zum Beispiel als Tabelle oder Text.
- **Alles herunterladen (.zip)** speichert alle Ergebnisse dieses Auftrags.
- Über der Auftragsliste steht **Alle Aufträge herunterladen**. **Gesamter Batch
  (ZIP)** enthält die Ergebnisse aller fertigen Aufträge, **Kombinierte JSONL
  (docint)** ihre Transkripte in einer Datei für den Datenimport in docint.

## Den Zweck angeben

Oben in der Kopfzeile geben Sie an, wofür Sie die App benutzen:

1. Klicken Sie auf **Kein Zweck angegeben** oder **Zweck erforderlich**.
2. Tragen Sie ein **Aktenzeichen**, eine **Begründung** oder beides ein.
3. Klicken Sie auf **Speichern**.

Der Zweck gilt für alles, was Sie danach in Nextext tun, und wird dabei
protokolliert. Ein Auftrag behält den Zweck, der beim Start angegeben war. Ändern
Sie ihn deshalb, bevor Sie Dateien zu einer anderen Sache starten. Steht dort
**Zweck erforderlich**, fragt die App danach, sobald eine Aktion ihn braucht.

## Gut zu wissen

- Prüfen Sie die Ergebnisse an der Aufnahme, bevor Sie sich darauf stützen. Die
  KI-Modelle verhören sich, zum Beispiel bei Namen, Zahlen und Dialekten. Auch
  Sprecher, Gesichter und Markierungen können falsch zugeordnet sein.
- Fehlt der Reiter **Hatespeech**, obwohl Sie die Auswertung gewählt haben, wurde
  nichts markiert. Das beweist nicht, dass nichts vorkommt.
- Nextext ist keine Ablage. Aufträge bleiben, bis Sie sie löschen oder der Dienst
  neu startet, zum Beispiel bei einem Update. Laden Sie herunter, was Sie
  behalten wollen.
- Löschen Sie Aufträge, die Sie nicht mehr brauchen.

## Wenn etwas nicht klappt

| Was Sie sehen | Was Sie tun können |
|---|---|
| **Starten** lässt sich nicht anklicken | Es ist keine Datei ausgewählt, oder eine Datei ist zu groß. |
| „Datei konnte nicht dekodiert werden“ | Prüfen Sie, ob sich die Datei auf Ihrem Rechner abspielen lässt, oder wandeln Sie sie in ein anderes Format um. |
| „Ein Modelldienst (Inferenz) war nicht erreichbar.“ | Starten Sie die Datei später noch einmal. |
| „Diese Datei kann im Browser nicht abgespielt werden.“ | Spielen Sie Ihre Originaldatei auf dem Rechner ab. Die Ergebnisse sind davon nicht betroffen. |
| „Ihre Anmeldung ist abgelaufen“ | Laden Sie die Seite neu und melden Sie sich an. Ihre Aufträge sind noch da. |
| Ihre Aufträge sind verschwunden | Der Dienst wurde neu gestartet. Starten Sie die Dateien noch einmal. |

Kommen Sie nicht weiter, wenden Sie sich an den Support. Den Kontakt finden Sie
auf der Startseite unter **Problem melden**. Zur Startseite kommen Sie oben
links über **Übersicht**.
