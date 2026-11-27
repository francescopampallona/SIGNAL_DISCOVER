# Signal Discover

Applicazione Python con interfaccia desktop in italiano per cercare segnali con **HackRF One**, analizzare automaticamente ogni frequenza candidata e mostrare nell'elenco solo i risultati con una famiglia di modulazione assegnata. La scansione copre un intervallo configurabile entro **1–6000 MHz**, il campo operativo dichiarato per HackRF One. Gli strumenti ufficiali `hackrf_sweep` e `hackrf_transfer` gestiscono la ricezione; NumPy e SciPy elaborano i dati, mentre Tkinter e Matplotlib mostrano risultati e grafici.

L'analisi propone una possibile famiglia di modulazione con confidenza qualitativa. Lo stato della **cifratura resta indeterminabile**: la sola forma d'onda non permette di stabilire se i dati siano cifrati. Questa versione non implementa decodificatori di protocollo o decrittazione.

## Installazione su Windows

Occorrono Python 3.9 o successivo con Tkinter e, per la ricezione reale, gli HackRF Tools e il dispositivo correttamente riconosciuto dal sistema. Un'installazione Python recente è consigliata. Da un terminale aperto nella cartella del progetto:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Avvio normale:

```powershell
.venv\Scripts\python -m signal_discover
```

In alternativa, fai doppio clic su **avvia.bat**. Il launcher usa prima il Python della cartella `.venv`, se presente, e verifica le dipendenze senza installarle automaticamente.

Per provare l'interfaccia senza dispositivo:

```powershell
.venv\Scripts\python -m signal_discover --demo
```

Oppure fai doppio clic su **avvia_demo.bat**. La modalità demo genera segnali sintetici ed è indicata nell'interfaccia e nei risultati; non misura l'ambiente radio e non certifica il funzionamento dell'hardware.

### Collegamento di HackRF One

1. Installa gli **HackRF Tools**. La [guida ufficiale per Windows](https://hackrf.readthedocs.io/en/latest/installing_hackrf_software.html) indica radioconda oppure i binari del progetto come opzioni disponibili.
2. Collega HackRF One via USB e verifica che il driver USB necessario alla distribuzione scelta sia correttamente installato. Segui le istruzioni di quella distribuzione per il driver e le relative librerie.
3. Aggiungi al `PATH` la cartella contenente `hackrf_info.exe`, `hackrf_sweep.exe` e `hackrf_transfer.exe`, oppure seleziona quella cartella nelle impostazioni dell'applicazione. Le DLL richieste devono essere accessibili agli eseguibili.
4. Esegui `hackrf_info` nello stesso ambiente per verificare il riconoscimento del dispositivo, oppure usa la verifica dispositivo nell'applicazione. Chiudi altri programmi che stanno usando HackRF.

I pacchetti Python non includono gli HackRF Tools. Se gli eseguibili, le DLL o il dispositivo non sono disponibili, l'applicazione mostra l'errore e permette comunque di usare la modalità demo. Nessun test in modalità demo sostituisce una prova con la radio collegata.

### Installazione locale configurata su questo PC

Gli **HackRF Tools 2026.01.3** e le DLL necessarie sono installati in `tools/hackrf/Library/bin`, con pacchetti Windows x64 di [conda-forge](https://github.com/conda-forge/hackrf-feedstock). Il percorso e il seriale del dispositivo sono memorizzati in `signal_discover.local.json`; l'app li carica automaticamente. Il pulsante **Salva impostazioni** conserva le preferenze successive. La modalità demo rimane una scelta esplicita di ogni avvio.

Il dispositivo collegato è stato riconosciuto come HackRF One r10, con driver WinUSB e firmware 2024.02.1. Il firmware e i driver esistenti sono stati mantenuti. Gli strumenti sono locali al progetto, senza modifiche al PATH di sistema. La provenienza e gli SHA256 dei pacchetti sono registrati in `tools/hackrf-packages.json`; `tools/hackrf/installed.json` contiene anche i checksum dei file installati e le licenze sono in `tools/hackrf/licenses`.

Per reinstallare la stessa copia locale, se necessario:

```powershell
.venv\Scripts\python -m pip install zstandard
.venv\Scripts\python tools\install_hackrf.py
```

L'installer usa i runtime Microsoft Visual C++ e UCRT già presenti su questo PC. Non installa driver USB e non aggiorna il firmware.

La verifica reale della scansione energetica, precedente all'introduzione della classificazione automatica di tutti i candidati, ha completato tre passate 1–6000 MHz, con **61.190 bin** e **151 candidati** usando soglia 15 dB e almeno due presenze. Il numero di candidati dipende dall'ambiente RF e dalle impostazioni: non equivale al numero di stazioni né al numero di righe che supereranno il filtro di modulazione. È stata verificata anche un'acquisizione di 2 milioni di campioni a 8 MS/s nella banda FM; sul segnale intorno a 107.2 MHz l'analisi ha proposto FM con confidenza media. I risultati sono in `verification/full_verifica.json`, `verification/full_frequenze.csv`, `verification/fm_verifica.json` e `verification/fm_analisi.json`.

Per ripetere la prova con i parametri di soglia e persistenza attualmente salvati, chiudi eventuali altre acquisizioni e usa:

```powershell
.venv\Scripts\python tools\verify_hardware.py --band full
.venv\Scripts\python tools\verify_hardware.py --band fm
```

I comandi eseguono solo ricezione e aggiornano i file in `verification`. Questa utility conserva l'elenco dei candidati energetici grezzi; la prova FM comprende una breve acquisizione IQ e l'analisi del candidato più forte. Non esegue la nuova classificazione automatica dell'intero elenco. In presenza di più finestre già aperte, riavvia l'app per caricare tutte le modifiche al codice e alla configurazione.

Su Linux installa anche Tkinter, se la distribuzione lo fornisce separatamente, e gli HackRF Tools tramite il gestore pacchetti. La [documentazione ufficiale](https://hackrf.readthedocs.io/en/latest/installing_hackrf_software.html) riporta i comandi per i sistemi supportati. In un ambiente virtuale Linux/macOS l'eseguibile è `.venv/bin/python`.

## Uso

1. Scegli la modalità reale oppure demo, quindi imposta la frequenza iniziale e finale in MHz. Per una prima ricerca completa usa 1 e 6000.
2. Imposta la risoluzione FFT, il numero di passate e la soglia in dB sopra il rumore stimato. I valori iniziali del programma sono bin da 100 kHz, tre passate e soglia di 10 dB; le impostazioni locali salvate hanno precedenza. Per una ricerca ampia, soglia **15 dB** e almeno **due presenze** sono un punto di partenza utile per ridurre i candidati occasionali. Più passate aumentano le occasioni di osservare segnali intermittenti.
3. Premi **Scansiona e analizza**. La prima fase percorre l'intervallo e aggiorna lo spettro energetico, consultabile con **Mostra spettro**. Lo spettro parte nascosto per lasciare più spazio alla tabella. La seconda fase acquisisce e analizza, in sequenza, **tutti i candidati** che soddisfano soglia e presenze minime. L'avanzamento distingue le due fasi e indica quanti candidati sono già stati analizzati.
4. L'elenco si popola progressivamente solo con segnali a cui l'analisi assegna una famiglia di modulazione, riportata nella colonna dedicata insieme alla confidenza. I risultati non determinati e l'ipotesi generica ambigua “QAM / OFDM possibili” restano esclusi. Una famiglia identificabile, per esempio PSK, può comparire anche con confidenza bassa: resta un'ipotesi da valutare.
5. Fai clic su una riga per vedere immediatamente l'analisi già memorizzata: spettro, andamento temporale, costellazione, modulazione e limiti della misura. Il clic non avvia una nuova acquisizione e funziona anche mentre vengono analizzati gli altri candidati. Per approfondire una frequenza scelta da te rimane disponibile l'analisi manuale.
6. Esporta l'elenco filtrato in CSV e il rapporto del dettaglio selezionato in JSON. Il CSV comprende famiglia, ipotesi completa, confidenza, misure dell'analisi e relativo orario. La provenienza reale o demo è riportata nei dati esportati. I CSV dell'utility di verifica hardware contengono invece candidati grezzi, indicati come `scan_candidate`, con le colonne di classificazione vuote.

È possibile interrompere un'operazione. Durante la classificazione automatica, l'interruzione conserva i risultati già completati. Interrompere la prima fase di scansione termina la ricerca senza avviare successive acquisizioni IQ. Scansione e acquisizione approfondita usano la stessa radio e vengono eseguite una alla volta; consultare un dettaglio memorizzato non occupa la radio.

L'analisi automatica non applica un limite nascosto al numero di candidati. Su tutto lo spettro può richiedere molto più tempo della sola scansione, perché ogni candidato comporta una nuova acquisizione e un'elaborazione. Ridurre l'intervallo, aumentare la soglia o richiedere più presenze riduce il lavoro, ma può anche escludere segnali deboli o intermittenti. Un elenco vuoto significa che nessun candidato ha ottenuto una famiglia ammessa dal filtro, non che lo spettro sia necessariamente privo di segnali.

Il guadagno LNA è configurabile da 0 a 40 dB a passi di 8; il VGA da 0 a 62 dB a passi di 2. Un guadagno troppo alto può saturare il ricevitore e produrre falsi segnali. L'amplificatore RF e l'alimentazione della porta antenna sono mantenuti disattivati. I comandi emessi dall'applicazione sono esclusivamente di ricezione.

## Interpretazione dei risultati

- **Frequenza:** una stima dipendente dalla risoluzione dei bin e dalla calibrazione dell'oscillatore; la prima scansione serve a trovare candidati da approfondire.
- **Banda:** una stima spettrale. Segnali vicini possono apparire uniti nella scansione grossolana; restringi l'intervallo e aumenta la risoluzione per distinguerli.
- **Livello in dB:** valore relativo prodotto dalla misura, non potenza assoluta calibrata in dBm. Cambiare guadagno o impostazioni FFT può cambiare il livello riportato.
- **SNR:** stima ricavata dal segnale e dal fondo osservato; interferenze, bande affollate e rumore non uniforme ne limitano l'affidabilità.
- **Modulazione:** ipotesi euristica ricavata dalle proprietà dei campioni IQ, con confidenza qualitativa e possibili alternative. La confidenza non è una probabilità calibrata. L'elenco automatico richiede una famiglia assegnata e nasconde risultati sconosciuti o generici, ma ciò non rende certe le etichette mostrate. Una classificazione incerta è prevista soprattutto con poco segnale, più trasmissioni sovrapposte o una cattura breve.
- **Cifratura:** “indeterminabile” significa che la misura non dispone di evidenze sufficienti. Segnali digitali, rumore apparente, alta entropia o una costellazione complessa non dimostrano la cifratura. Servirebbe riconoscere e decodificare un protocollo che esponga indicatori attendibili; questa funzione non è implementata.

## Limiti della scansione

La scansione percorre le frequenze in sequenza: **non osserva contemporaneamente tutti i 6 GHz**. Non è possibile garantire di rilevare ogni trasmissione, in particolare impulsi brevi, segnali sotto soglia o trasmissioni avvenute mentre la radio era sintonizzata altrove. Antenna, cavo, filtri, rumore, guadagno e saturazione influenzano i risultati.

Una risoluzione grossolana facilita la ricerca su un intervallo ampio ma può nascondere segnali stretti o unirne diversi. Per approfondire una banda, riduci l'intervallo di scansione e scegli bin più piccoli. Le frequenze elencate provengono da rilevamenti energetici con una successiva ipotesi di modulazione; non sono identificazioni certe di stazioni o servizi. Un segnale intermittente può essere presente durante la scansione e sparire prima della sua acquisizione IQ, venendo quindi escluso dall'elenco filtrato.

L'acquisizione approfondita supporta 8, 10, 12.5, 16 e 20 MS/s, con durata configurabile. Il valore predefinito è 8 MS/s per 0.25 secondi. La documentazione HackRF [sconsiglia il campionamento sotto 8 MHz](https://hackrf.readthedocs.io/en/latest/sampling_rate.html). La banda istantanea della cattura resta limitata: segnali più ampi possono essere troncati e la loro analisi incompleta. Catture più lunghe e frequenze di campionamento maggiori richiedono più memoria e più tempo di calcolo.

Per contenere i tempi di calcolo, nelle catture reali più lunghe il programma cerca l'intervallo con maggiore energia nel canale selezionato lungo tutta la registrazione. Calcola le misure su una finestra di massimo 0.25 secondi e 4 milioni di campioni, indicando l'intervallo scelto nel rapporto. La demo genera al massimo questa durata di campioni e segnala l'eventuale limitazione nelle note. I campioni IQ temporanei vengono eliminati dopo la lettura; CSV e JSON conservano i risultati, non la registrazione grezza.

## Verifica del software

I test automatici usano campioni sintetici e simulazioni dei processi esterni:

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

Coprono la logica di elaborazione e il comportamento del software nelle condizioni simulate. Per la verifica completa occorre una prova con HackRF One, una sorgente nota e un'antenna appropriata.

La nuova procedura automatica si può verificare con `.venv\Scripts\python tools\verify_discovery.py`: esegue tre passate reali su 88–108 MHz, analizza ogni candidato e salva solo le famiglie assegnate in `verification/automatic_frequenze.csv`, insieme al riepilogo `automatic_verifica.json`. Non modifica le preferenze dell'app. Se tutte le analisi restano indeterminate, il CSV contiene soltanto l'intestazione: è il comportamento previsto dal filtro.

## Riferimenti

- [HackRF One: specifiche e campo operativo](https://hackrf.readthedocs.io/en/latest/hackrf_one.html)
- [HackRF Tools: formato di hackrf_sweep e campioni IQ](https://hackrf.readthedocs.io/en/latest/hackrf_tools.html)
- [Installazione ufficiale degli strumenti](https://hackrf.readthedocs.io/en/latest/installing_hackrf_software.html)
- [Sample rate e filtri di banda](https://hackrf.readthedocs.io/en/latest/sampling_rate.html)
