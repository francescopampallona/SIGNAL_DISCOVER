# Signal Discover

Applicazione Python con interfaccia desktop in italiano per cercare segnali con **HackRF One**, analizzare automaticamente ogni frequenza candidata e mostrare nell'elenco solo i risultati con una famiglia di modulazione assegnata. La scansione copre un intervallo configurabile entro **1–6000 MHz**, il campo operativo dichiarato per HackRF One. Gli strumenti ufficiali `hackrf_sweep` e `hackrf_transfer` gestiscono scansioni e acquisizioni; su Windows l'ascolto continuo usa direttamente la DLL `libhackrf` locale. NumPy e SciPy elaborano i dati, mentre Tkinter e Matplotlib mostrano risultati e grafici.

L'analisi propone una possibile famiglia di modulazione con confidenza qualitativa. Aprendo un dettaglio, l'app prova inoltre a ricavare un'anteprima dei contenuti nei formati supportati: audio AM/FM, testo AX.25 AFSK1200 e video analogico monocromatico sperimentale. Per AM e FM è disponibile anche **l'ascolto continuo in tempo reale**, avviato dall'utente. Lo stato della **cifratura resta indeterminabile**: la sola forma d'onda e l'assenza di contenuti riconosciuti non permettono di stabilire se i dati siano cifrati. Non è implementata alcuna decrittazione.

## Installazione su Windows

Occorrono Python 3.9 o successivo con Tkinter e, per la ricezione reale, gli HackRF Tools e il dispositivo correttamente riconosciuto dal sistema. Un'installazione Python recente è consigliata. Da un terminale aperto nella cartella del progetto:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Le dipendenze includono `sounddevice` per l'uscita audio in tempo reale; su questo PC è installata la versione **0.5.6**. Se aggiorni una copia precedente dell'applicazione, esegui nuovamente il comando di installazione dei requisiti. L'ascolto live usa il dispositivo di uscita audio predefinito del sistema.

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
5. Fai clic su una riga per vedere immediatamente le misure RF già memorizzate: spettro, andamento temporale, costellazione, modulazione e limiti della misura. Il dettaglio comprende una scheda per le misure e una per il contenuto. Per una modulazione supportata, la prima apertura del contenuto richiede una **nuova breve acquisizione**, da cui tentare audio, testo o video. Se la classificazione automatica è ancora in corso, questa richiesta viene eseguita tra due acquisizioni dei candidati, poi la classificazione riprende. Per approfondire una frequenza scelta da te rimane disponibile l'analisi manuale; anche il suo risultato avvia la ricerca del contenuto.
6. Per un segnale AM o FM premi **Avvia ascolto live** nella scheda del contenuto. **Ferma ascolto** rilascia la radio; il volume si può regolare durante l'ascolto. **Ascolta anteprima** riproduce invece soltanto la breve registrazione già acquisita.
7. Esporta l'elenco filtrato in CSV e il rapporto del dettaglio selezionato in JSON. Il CSV comprende famiglia, ipotesi completa, confidenza, misure dell'analisi e relativo orario. La provenienza reale o demo è riportata nei dati esportati. I CSV dell'utility di verifica hardware contengono invece candidati grezzi, indicati come `scan_candidate`, con le colonne di classificazione vuote.

È possibile interrompere un'operazione. Durante la classificazione automatica, l'interruzione conserva i risultati già completati. Interrompere la prima fase di scansione termina la ricerca senza avviare successive acquisizioni IQ. Tutte le operazioni radio — scansione, analisi RF, acquisizione dei contenuti e ascolto live — condividono un solo ricevitore, senza accessi contemporanei al dispositivo. Consultare le misure memorizzate è immediato; un contenuto non ancora acquisito deve invece attendere il proprio turno.

L'analisi automatica non applica un limite nascosto al numero di candidati. Su tutto lo spettro può richiedere molto più tempo della sola scansione, perché ogni candidato comporta una nuova acquisizione e un'elaborazione. Ridurre l'intervallo, aumentare la soglia o richiedere più presenze riduce il lavoro, ma può anche escludere segnali deboli o intermittenti. Un elenco vuoto significa che nessun candidato ha ottenuto una famiglia ammessa dal filtro, non che lo spettro sia necessariamente privo di segnali.

Il guadagno LNA è configurabile da 0 a 40 dB a passi di 8; il VGA da 0 a 62 dB a passi di 2. Un guadagno troppo alto può saturare il ricevitore e produrre falsi segnali. L'amplificatore RF e l'alimentazione della porta antenna sono mantenuti disattivati. I comandi emessi dall'applicazione sono esclusivamente di ricezione.

### Radio DAB+ e TV digitale

La scheda **03 Radio e TV digitali** cerca i multiplex e legge i programmi trasmessi, indipendentemente dal filtro delle modulazioni della scansione analogica. Dopo un aggiornamento del programma, riavvia la finestra per vedere la nuova scheda.

1. Disattiva **Modalità demo**, apri la scheda digitale e scegli il profilo. Il profilo iniziale **Rai · Caltagirone (radio e TV)** cerca DAB+ **7C, 192,352 MHz** e **6D, 187,072 MHz**, quindi TV **26, 514 MHz**, **27, 522 MHz**, **37, 602 MHz** e **40, 626 MHz**. Il 6D è un'alternativa della Sicilia occidentale. Per Rai A vengono provati sia 26 sia 27: [Televideo Rai](https://www.televideo.rai.it/televideo/pub/catturaSottopagine.jsp?pagina=653&regione=SICILIA) riporta ancora 26H per Monte Lauro, mentre le rilevazioni locali riportano 27. Sono frequenze da provare, non una garanzia di copertura nel punto di ricezione.
2. Premi **Cerca multiplex e programmi**. Ogni tentativo richiede circa 12 secondi, oppure meno se il decoder legge subito i servizi. Se i guadagni iniziali sono entrambi inferiori a 32 dB e non ci sono servizi né saturazione ADC, il programma riprova una sola volta con **LNA/VGA 32/32 dB**. I guadagni effettivi sono riportati nel dettaglio e riutilizzati per l'ascolto del programma trovato; le preferenze salvate non vengono cambiate. La tabella mostra anche i tentativi senza aggancio. Il nome del multiplex e i programmi provengono dalle tabelle ricevute con controllo d'integrità: i nomi Rai attesi non vengono inseriti come risultati.
3. Seleziona un multiplex e un **Programma**, poi **Avvia ricezione**. Il DAB/DAB+ viene riprodotto continuamente sull'uscita audio predefinita, con nome e testo **DLS** quando disponibili. Per i programmi TV l'audio e il video compaiono nella stessa scheda. Il video viene ridimensionato a un massimo di **640 × 360, 12 fotogrammi/s**; l'uscita audio è stereo a 48 kHz. Il cursore regola il volume; **Ferma** chiude ricezione e riproduzione.
4. Per estendere la ricerca scegli **DAB+ · tutti i blocchi VHF** oppure **TV · tutti i canali UHF (21–48)**. Le ricerche complete richiedono diversi minuti e si possono interrompere. La scansione usa i guadagni LNA/VGA della barra laterale; estremi, soglia e bin della scansione analogica non limitano questi profili digitali.

La selezione di un programma richiede un servizio realmente identificato. La modalità demo mostra soltanto forme d'onda OFDM sintetiche e non contiene programmi riproducibili. Le operazioni digitali, quelle analogiche e l'ascolto FM condividono la stessa gestione esclusiva di HackRF. Non sono utilizzati streaming Internet per sostituire una mancata ricezione via antenna.

Su Windows sono installati localmente **welle-cli 2.2** per DAB/DAB+ e **DecDVB-T 0.5.2** per DVB-T/T2, con download ufficiali e SHA256 registrati. FFmpeg, già presente su questo PC, converte i flussi ricevuti in audio/video per l'interfaccia. Per reinstallare i decoder:

```powershell
.venv\Scripts\python tools\install_digital_decoders.py --dab
.venv\Scripts\python tools\install_decdvbt.py
```

L'estrazione del pacchetto DAB richiede 7-Zip. Il programma non modifica driver, firmware o PATH di sistema. `welle-cli` 2.2 è l'ultima CLI ufficiale distribuita per Windows: durante una sessione DAB apre un server HTTP temporaneo su una porta assegnata automaticamente. La versione originale ascolta su tutte le interfacce; l'app usa esclusivamente `127.0.0.1` e non crea eccezioni al firewall. Alla fine della sessione il server viene chiuso. I decoder sono processi locali; non richiedono account.

La TV usa un file temporaneo sparse NTFS: i blocchi consumati vengono liberati e il file viene eliminato a fine ricezione. L'arretrato è limitato; i buffer audio/video non crescono con la durata dell'ascolto. Il decoder DVB-T2 seleziona il primo PLP dati: altri PLP e particolari configurazioni di trasmissione possono richiedere supporto aggiuntivo. Un programma che segnala accesso condizionato non viene riprodotto; il flag trasmesso non equivale a un'analisi crittografica del contenuto. Vedi anche [documentazione del decoder TV](tools/TV_RUNTIME.md).

L'acquisizione TV usa ora libhackrf nativa a **20 MS/s**, filtro analogico **15 MHz** e oscillatore locale spostato di **1 MHz**. Il decoder riceve i campioni su un collegamento TCP locale e applica la sintonia digitale corretta: l'intero canale da 8 MHz resta nel filtro. Sono visibili byte acquisiti, perdite della coda e saturazione ADC; un errore di acquisizione non viene trattato come semplice assenza di programmi.

**Verifiche:** la catena DVB-T/T2 è stata provata con IQ sintetici e tabelle CRC valide; la prova completa DVB-T2 → TS → player ha prodotto 74 fotogrammi e 5,9 secondi di audio, senza perdita di pacchetti. Questi sono test offline. La prova via antenna sui tre canali TV, 12 secondi per canale con LNA/VGA 16/16 e 32/16, ha ricevuto IQ ma **non ha decodificato programmi** con la telescopica corta attuale. I rapporti sono in `verification/tv_rx_16_16.json` e `verification/tv_rx_32_16.json`. Per ripetere la ricerca reale senza cambiare le preferenze:

```powershell
.venv\Scripts\python tools\verify_digital.py --family all --lna 32 --vga 16
```

Sono disponibili `--family dab`, `tv`, `all`, `--seconds 1..30` e `--output`. Antenna, posizione, guadagno e qualità del segnale determinano l'aggancio: vedere energia RF non basta a decodificare un multiplex.

La prova DAB reale ha acquisito circa **374 milioni di campioni** sui blocchi 7C/6D con LNA/VGA 32/16 e, sul 7C, anche 32/32, senza servizi FIC agganciati (`verification/dab_real_probe.json`). Due prove non hanno perso blocchi IQ; quella sul 6D ne ha persi sette. Una successiva scansione 174–240 MHz ha selezionato i candidati energetici 11D, 6D e 10C: le tre acquisizioni da 12 secondi non hanno perso blocchi, ma non hanno identificato servizi (`verification/dab_band_energy_probe.json`).

La verifica offline con il [campione IQ BBC National DAB pubblicato da SDRangel](https://www.sdrangel.org/iq-files/) ha identificato **12 servizi** e decodificato **2 secondi di audio stereo BBC Radio 1**, 96.000 frame a 48 kHz, tramite welle-cli e FFmpeg (`verification/dab_public_result.json`). Questo campione usa **DAB classico MP2**: valida il percorso completo audio del decoder, ma non costituisce una ricezione locale né una prova positiva HE-AAC/DAB+. Sono stati verificati anche quattro servizi FIC sintetici, il ponte IQ e l'arresto. L'audio della fixture OnAir è risultato incompatibile anche con la lettura diretta di welle-cli e non è stato usato come prova positiva. La ricezione di programmi Rai via antenna resta da verificare con un segnale sufficiente.

### Diagnosi della ricezione del 28 novembre 2026

Le nuove prove distinguono il funzionamento software dall'aggancio di un'emittente. Antenna dichiarata: telescopica del bundle, completamente estesa, in casa; non è stato possibile spostarla o confrontarla con un'antenna TV esterna.

- **Software DAB:** il campione BBC è stato ricostruito a 8 MS/s con lo stesso offset del vero HackRF, quindi passato attraverso l'intero ponte IQ, welle-cli e FFmpeg. Sono stati letti 11 servizi audio, audio stereo e DLS, senza perdite. È stata corretta la conversione CU8 dello zero da 127 a 128 e l'arrotondamento; quel piccolo errore non dimostra da solo la causa della mancata ricezione reale.
- **Software TV:** sostituito l'ingresso diretto che usava 10 MS/s e filtro circa 7,5 MHz con il percorso a 20 MS/s descritto sopra. Il test DVB-T2 dell'intera catena nativa/TCP/decoder identifica un servizio. È stata corretta anche la diagnostica OFDM: rimuove la componente continua originale prima della sintonia digitale, senza abbassare le soglie di riconoscimento.
- **Radio reale:** misurati più guadagni, sintonia centrata e spostata, e brevi prove del preamplificatore RX. A 16/16 dB l'AC del segnale era circa mezzo conteggio ADC, mentre 40/40 dB saturava una prova FM: aumentare indiscriminatamente il guadagno non risolve la ricezione. Il programma effettua perciò un solo retry moderato a 32/32 quando appropriato.
- **DAB reale:** nessun servizio sulle catture del 7C, anche dopo confronto normale/coniugato, rimozione DC e amplificazione digitale. Mancano i simboli nulli periodici sufficienti per la sincronizzazione: non emerge un errore generale di inversione IQ, ricampionamento o scala digitale.
- **TV reale:** sette sessioni del nuovo ricevitore sui canali a 474, 482, 498, 522, 602 e 626 MHz hanno trasferito circa 19,6–19,8 MS/s, senza perdite nella coda applicativa né clipping. Si osservano tentativi di sincronizzazione, ma nessun programma MPEG-TS valido. La misura della coda non può certificare da sola l'assenza di perdite interne al dispositivo.

I risultati indicano un limite residuo del segnale ricevuto nella configurazione attuale; **non dimostrano che l'antenna sia guasta**. Per separare antenna, collegamento, posizione, disturbi e copertura serve un confronto fisico. I rapporti e gli spettri sono in `verification/rf_diagnosis/`; la verifica DAB completa è in `verification/dab_bbc_full_bridge_audit.json` e il confronto delle catture reali in `verification/dab_real_file_audit.json`. Il programma non ha riprodotto radio o TV da Internet durante le prove.

### Bande AM: onde medie e onde corte

Nel menu **SCANSIONE** sono disponibili questi profili, con bin FFT da **3 kHz**:

| Profilo | Intervallo scandito |
| --- | --- |
| **AM · onde medie (parziale)** | **1–1,6065 MHz** (1000–1606,5 kHz) |
| **AM · onde corte 49 m** | **5,9–6,2 MHz** |
| **AM · onde corte 31 m** | **9,4–9,9 MHz** |

La selezione imposta gli estremi e la risoluzione; conserva guadagni, soglia e numero di passate scelti dall'utente. Tornare a FM o allo spettro completo ripristina bin da 100 kHz. Gli estremi accettano ora anche MHz decimali, con il punto nei campi numerici, e sono salvati nelle preferenze. Modificare manualmente gli estremi aggiorna il menu a **Intervallo personalizzato** quando non coincidono con un profilo.

AM è una modulazione, non una singola banda: questi profili selezionano zone di radiodiffusione e **non forzano l'etichetta AM**. L'analisi riserva almeno ±6 kHz attorno al picco per non perdere le bande laterali quando la scansione rileva una portante in un solo bin. Rimangono possibili classificazioni diverse o nessun risultato. I tre profili hanno anche segnali sintetici in modalità demo, esplicitamente distinti dalle ricezioni reali.

La porzione inferiore delle onde medie è esclusa perché [HackRF One è dichiarato da 1 MHz](https://hackrf.readthedocs.io/en/stable/hackrf_one.html). La parte sotto 1 MHz richiede una soluzione diversa, per esempio un convertitore esterno e il relativo supporto software, che questa app non configura. Le [bande di radiodiffusione ITU](https://www.itu.int/en/ITU-R/terrestrial/broadcast/Pages/bands.aspx) comprendono anche le due finestre HF offerte qui.

Una telescopica corta adatta alle VHF può funzionare sulle FM e ricevere molto debolmente in onde medie/corte: l'antenna deve essere adatta alla banda cercata. Se si usa l'ANT500, [il produttore la specifica per 75 MHz–1 GHz](https://greatscottgadgets.com/ant500/), non per questi profili AM. Inoltre [Rai ha cessato le trasmissioni in onde medie l'11 settembre 2022](https://www.rainews.it/tgr/lombardia/video/2022/09/lom-addio-segnale-Am-692d7d4f-0ac2-4b66-884a-a677b4fd3e3e.html): la presenza di stazioni AM locali non è garantita. Antenna, rumore, propagazione e orario restano determinanti.

### Verifica dei profili AM

La scansione reale è stata provata con la telescopica corta indicata dall'utente, tre passate, soglia 10 dB e almeno una presenza. Tutte le scansioni e le successive acquisizioni sono terminate senza errori:

| Banda | LNA / VGA | Bin restituiti | Candidati analizzati | Classificazioni conservate |
| --- | --- | --- | --- | --- |
| Onde medie, 1–1,6065 MHz | 16 / 16 dB | 202 | 25 | 0 |
| Onde medie, 1–1,6065 MHz | 32 / 32 dB | 202 | 27 | 0 |
| Onde corte 49 m, 5,9–6,2 MHz | 32 / 32 dB | 100 | 17 | 0 |

Queste prove verificano la scansione entro i nuovi estremi precisi, **non una ricezione AM riuscita**. Un candidato energetico non è necessariamente una stazione, e l'elenco resta vuoto se la classificazione non trova evidenze sufficienti. I rapporti sono `verification/am_mw_16_16.json`, `am_mw_32_32.json` e `am_49m_32_32.json`. Il profilo 31 m è coperto dai test sintetici, senza una prova hardware in questa sessione.

Per ripetere la verifica senza riproduzione audio e senza cambiare le preferenze:

```powershell
.venv\Scripts\python tools\verify_am.py --band mw
.venv\Scripts\python tools\verify_am.py --band 49m --lna 32 --vga 32
```

Sono disponibili `--band mw`, `49m`, `31m`; guadagni e altri parametri vengono letti dalle preferenze se non specificati. Ogni prova ha un limite di due minuti e salva JSON e CSV in `verification`.

### Ascolto in tempo reale

**Avvia ascolto live** riceve e demodula continuamente il segnale selezionato a **48 kHz**. Per la **FM larga** l'uscita ha due canali: il decoder separa sinistra e destra quando aggancia il pilota stereo e torna al mono, uguale sui due canali, quando il pilota non è disponibile. AM e FM stretta rimangono mono. L'audio prosegue fino a **Ferma ascolto**, al cambio della riga selezionata, alla chiusura dell'app o a un errore del dispositivo. Cambiare riga arresta l'ascolto precedente; per ascoltare la nuova frequenza premi nuovamente il pulsante di avvio. Il cursore **Volume**, inizialmente al 25%, agisce sul flusso live senza riavviare la ricezione.

Se è ancora in corso la classificazione automatica, la richiesta live attende la fine dell'acquisizione corrente. La classificazione rimane in pausa durante l'ascolto e **riprende dopo Ferma ascolto**, conservando i risultati già ottenuti. Il pulsante generale di interruzione arresta invece l'intera operazione. Questa gestione evita di usare contemporaneamente HackRF per due frequenze.

Nella banda 87,5–108 MHz il ricevitore live usa il profilo **FM larga, con canale da 200 kHz**. Se una frequenza inserita manualmente in questa banda non ha ottenuto una classificazione FM, l'interfaccia può offrire l'ascolto come **tentativo manuale**: l'attivazione di quel profilo non cambia l'etichetta della classificazione e non prova la presenza di una stazione FM. Fuori da questa banda, il live è disponibile per le famiglie AM o FM riconosciute.

L'ascolto live è separato dalla cache delle anteprime. Non ripete in ciclo il breve WAV e non viene esportato dal pulsante **Salva WAV**, che conserva l'anteprima. La modalità demo produce un segnale sintetico continuo e resta indicata come demo.

Durante l'ascolto FM larga l'indicatore mostra **Stereo** soltanto quando il pilota è agganciato e la separazione stereo è effettivamente attiva. In caso contrario mostra **Mono · pilota non agganciato**. La presenza di due canali nel dispositivo audio, da sola, non significa che il segnale ricevuto sia stereo. La breve funzione **Ascolta anteprima** e il relativo WAV restano mono.

Il decoder live tenta anche la ricezione **RDS**: mostra il **nome stazione (PS)**, il **RadioText** e il codice **PI** quando disponibili. I testi provengono da gruppi RDS con controllo CRC valido e sono mostrati solo dopo ricezione completa e ripetuta; non vengono cercati o inventati a partire dalla frequenza. In assenza di un testo verificato compare **in attesa RDS**. La stazione può non trasmettere RadioText, il messaggio può richiedere più tempo del nome, oppure la qualità del segnale può non consentirne la decodifica. Sono supportati PS e RadioText; questo non equivale alla decodifica di tutti i servizi RDS.

Il cambio di frequenza e un nuovo avvio live cancellano i dati della sessione precedente. Le interruzioni del flusso RDS azzerano anche la ricostruzione dei testi, evitando di unire frammenti di trasmissioni diverse. **Ferma ascolto** conserva gli ultimi valori sotto **Ultimi dati ricevuti**; un aggiornamento dell'anteprima sulla stessa frequenza li mantiene. Il rapporto JSON include questi metadati radio con provenienza e orario, senza campioni IQ, audio o multiplex. Le verifiche stereo/RDS e i loro limiti sono riportati più avanti, separatamente dalla precedente prova mono.

### Riconoscimento delle stazioni FM

Nella banda 87,5–108 MHz la verifica FM usa un canale da **200 kHz**, anche quando la scansione energetica ha trovato soltanto una porzione stretta del segnale. Cerca inoltre un **pilota a 19 kHz** stabile nel segnale demodulato, con caratteristiche compatibili con il multiplex FM. Il risultato “FM broadcast stereo (pilota 19 kHz rilevato)” indica questa evidenza nella forma d'onda. **L'anteprima registrata rimane mono**; il decoder live verifica nuovamente il pilota sui campioni correnti per separare i canali. In assenza di un pilota verificato, una compatibilità con audio FM può essere riportata come “FM broadcast mono possibile”, con confidenza bassa. La sola appartenenza alla banda FM non determina la classificazione.

Per le acquisizioni reali in questa banda, se il picco delle componenti IQ resta sotto il **12% del fondo scala ADC** e non è rilevato clipping apprezzabile, l'app può effettuare una seconda acquisizione con **LNA e VGA almeno a 32 dB**, conservando eventuali guadagni già superiori. Il risultato della seconda cattura viene valutato prima di essere conservato. Gli eventuali guadagni adottati rimangono associati a quel segnale e vengono riutilizzati nel suo dettaglio; **non modificano le preferenze globali salvate**. Non si tratta di un controllo automatico continuo del guadagno durante l'ascolto.

## Anteprima dei contenuti

L'anteprima tenta soltanto formati per i quali esiste un'elaborazione dedicata. Non basta che un segnale sia digitale o che la sua modulazione sia stata stimata per ricavarne automaticamente il contenuto.

| Contenuto | Supporto e criterio | Consultazione ed esportazione |
| --- | --- | --- |
| Audio | Demodulazione AM e FM mono. Un risultato indica **audio possibile**, che può contenere voce, musica, toni, dati udibili o rumore; non identifica semanticamente voce o musica. | **Ascolta anteprima**, **Ferma riproduzione** e volume iniziale al 25%; esportazione WAV PCM a 16 bit. La riproduzione della breve anteprima usa `winsound` ed è disponibile su Windows; sugli altri sistemi resta l'esportazione WAV. L'ascolto live usa invece `sounddevice`. |
| Testo | AX.25 su AFSK1200 Bell 202: soltanto frame UI con PID `0xF0`, struttura e indirizzi validi, FCS CRC-16/X.25 corretto e payload ASCII leggibile. Frame incompleti, corrotti, binari o non supportati non diventano testo. | Lettura del testo ricevuto, con mittente e destinatario del frame, ed esportazione TXT. |
| Video | Anteprima analogica AM/FM sperimentale in bianco e nero, abilitata solo quando sono verificati sincronismi orizzontali e verticali ripetuti. Riconosce cadenze 625/50 compatibili con PAL/SECAM e 525/59,94 compatibili con NTSC; la cadenza non identifica il sistema colore. | Riproduzione di una breve sequenza di campi nella finestra ed esportazione GIF. Non è una ricezione video continua e non ricostruisce colore o interlacciatura completa. |

Per AM, FM e FSK l'acquisizione del contenuto usa normalmente **2 secondi a 8 MS/s**. Se la banda indicativa è almeno 500 kHz, usa **0,5 secondi a 20 MS/s**, così da cercare anche un eventuale video analogico sufficientemente ampio. Una cattura breve può non contenere un pacchetto completo o un numero sufficiente di sincronismi. In demo restano i limiti del generatore sintetico: al massimo 0,25 secondi e 4 milioni di campioni, con durata effettiva indicata nelle note.

Nelle brevi anteprime l'audio FM di banda larga è mono, con de-enfasi a 50 µs. La separazione stereo e la ricerca dei testi RDS sono disponibili nell'ascolto live, non nel WAV dell'anteprima. Il decoder video mostra fino a 12 campi a risoluzione ridotta, ricavati dalla parte iniziale della cattura. Queste anteprime servono a esaminare il segnale e non sostituiscono ricevitori o decodificatori dedicati.

Il programma mantiene in memoria **fino a otto anteprime recenti**. Riaprire un contenuto ancora presente nella cache riutilizza l'anteprima e non occupa la radio. **Riprova contenuto** richiede una nuova acquisizione, utile se il segnale era intermittente. Se selezioni rapidamente più frequenze, la richiesta in attesa più recente sostituisce le precedenti, mentre l'acquisizione eventualmente già iniziata viene completata. Una nuova scansione svuota questa cache. Le misure RF e il contenuto possono quindi riferirsi a istanti diversi: un segnale può cambiare o sparire tra le due acquisizioni.

Non sono implementati decodificatori generici per DMR, ATSC, Wi-Fi o flussi multimediali digitali arbitrari. DAB/DAB+ e DVB-T/T2 hanno una ricerca e una ricezione dedicate nella scheda digitale, descritte sopra. Un risultato **contenuto non determinabile** può dipendere da un formato non supportato, una cattura insufficiente, una stima di modulazione errata o scarsa qualità del segnale; non dimostra che il contenuto sia cifrato. La verifica dei frame AX.25 conferma la struttura e l'integrità del pacchetto ricevuto, non l'identità del mittente.

## Interpretazione dei risultati

- **Frequenza:** una stima dipendente dalla risoluzione dei bin e dalla calibrazione dell'oscillatore; la prima scansione serve a trovare candidati da approfondire.
- **Banda:** una stima spettrale. Segnali vicini possono apparire uniti nella scansione grossolana; restringi l'intervallo e aumenta la risoluzione per distinguerli.
- **Livello in dB:** valore relativo prodotto dalla misura, non potenza assoluta calibrata in dBm. Cambiare guadagno o impostazioni FFT può cambiare il livello riportato.
- **SNR:** stima ricavata dal segnale e dal fondo osservato; interferenze, bande affollate e rumore non uniforme ne limitano l'affidabilità.
- **Modulazione:** ipotesi euristica ricavata dalle proprietà dei campioni IQ, con confidenza qualitativa e possibili alternative. La confidenza non è una probabilità calibrata. L'elenco automatico richiede una famiglia assegnata e nasconde risultati sconosciuti o generici, ma ciò non rende certe le etichette mostrate. Una classificazione incerta è prevista soprattutto con poco segnale, più trasmissioni sovrapposte o una cattura breve.
- **Cifratura:** “indeterminabile” significa che la misura non dispone di evidenze sufficienti. Segnali digitali, rumore apparente, alta entropia o una costellazione complessa non dimostrano la cifratura. Servirebbe riconoscere un protocollo che esponga indicatori attendibili e verificarli; i decoder di anteprima presenti non implementano questo accertamento.

## Limiti della scansione

La scansione percorre le frequenze in sequenza: **non osserva contemporaneamente tutti i 6 GHz**. Non è possibile garantire di rilevare ogni trasmissione, in particolare impulsi brevi, segnali sotto soglia o trasmissioni avvenute mentre la radio era sintonizzata altrove. Antenna, cavo, filtri, rumore, guadagno e saturazione influenzano i risultati.

Una risoluzione grossolana facilita la ricerca su un intervallo ampio ma può nascondere segnali stretti o unirne diversi. Per approfondire una banda, riduci l'intervallo di scansione e scegli bin più piccoli. Le frequenze elencate provengono da rilevamenti energetici con una successiva ipotesi di modulazione; non sono identificazioni certe di stazioni o servizi. Un segnale intermittente può essere presente durante la scansione e sparire prima della sua acquisizione IQ, venendo quindi escluso dall'elenco filtrato.

L'acquisizione approfondita supporta 8, 10, 12.5, 16 e 20 MS/s, con durata configurabile. Il valore predefinito è 8 MS/s per 0.25 secondi. La documentazione HackRF [sconsiglia il campionamento sotto 8 MHz](https://hackrf.readthedocs.io/en/latest/sampling_rate.html). La banda istantanea della cattura resta limitata: segnali più ampi possono essere troncati e la loro analisi incompleta. Catture più lunghe e frequenze di campionamento maggiori richiedono più memoria e più tempo di calcolo.

Per contenere i tempi di calcolo delle **misure RF**, nelle catture reali più lunghe il programma cerca l'intervallo con maggiore energia nel canale selezionato lungo tutta la registrazione. Calcola le misure su una finestra di massimo 0.25 secondi e 4 milioni di campioni, indicando l'intervallo scelto nel rapporto. La ricerca dei contenuti usa un'acquisizione separata e i rispettivi decoder. La demo genera al massimo questa durata di campioni e segnala l'eventuale limitazione nelle note. I campioni IQ temporanei vengono eliminati dopo la lettura; CSV e JSON conservano i risultati, non la registrazione grezza. WAV, TXT e GIF consentono di conservare separatamente le anteprime disponibili.

## Verifica del software

I test automatici usano campioni sintetici e simulazioni dei processi esterni:

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

Coprono la logica di elaborazione e il comportamento del software nelle condizioni simulate. Per la verifica completa occorre una prova con HackRF One, una sorgente nota e un'antenna appropriata.

I decoder di contenuto sono verificati con segnali sintetici e casi negativi. Le prove hardware descritte sopra riguardano scansione e misure RF: non costituiscono una verifica della ricezione reale di testo AX.25 o video analogico. Un contenuto dimostrativo non è una trasmissione ricevuta dall'ambiente.

Prima dell'aggiornamento del riconoscimento FM, l'acquisizione del contenuto era stata provata con HackRF riaprendo una precedente analisi a circa 107,2 MHz: erano stati acquisiti **2 secondi reali a 8 MS/s**, senza un contenuto che superasse i controlli dei decoder. Le classificazioni di quella prova erano risultate ambigue. È un risultato storico della versione precedente, non una verifica di ascolto audio reale riuscito né l'esito del riconoscimento FM attuale.

Per ripetere la prova completa di classificazione e contenuto su una frequenza scelta: `.venv\Scripts\python tools\verify_content.py --frequency-mhz 107.2 --bandwidth-khz 200`. Per simulare l'apertura di un dettaglio già classificato: `.venv\Scripts\python tools\verify_content.py --previous-analysis verification\fm_analisi.json`. La seconda forma riusa soltanto le misure RF del rapporto e acquisisce nuovi campioni per il contenuto. Entrambe salvano un nuovo JSON in `verification` e un WAV soltanto se è disponibile audio; non avviano la riproduzione e non modificano le preferenze.

La nuova procedura automatica si può verificare con `.venv\Scripts\python tools\verify_discovery.py`: esegue tre passate reali su 88–108 MHz, analizza ogni candidato e salva solo le famiglie assegnate in `verification/automatic_frequenze.csv`, insieme al riepilogo `automatic_verifica.json`. Non modifica le preferenze dell'app. Se tutte le analisi restano indeterminate, il CSV contiene soltanto l'intestazione: è il comportamento previsto dal filtro.

### Verifica del riconoscimento FM aggiornato

Una prova reale su **98–108 MHz**, con le impostazioni dell'interfaccia — tre passate, bin da **100 kHz**, soglia **10 dB** e almeno **una presenza** — ha rilevato **14 candidati** e conservato **2 classificazioni**, entrambe FM con pilota stereo verificabile:

| Frequenza stimata | Risultato | Contrasto del pilota | Guadagni usati LNA / VGA |
| --- | --- | --- | --- |
| 98,699485 MHz | FM broadcast con pilota stereo | 20,504 dB | 32 / 32 dB |
| 105,104151 MHz | FM broadcast con pilota stereo | 11,364 dB | 32 / 32 dB |

Il rapporto è `verification/fm_current_settings.json`. Il risultato è stato ottenuto con bin da 100 kHz, senza richiedere una scansione a 25 kHz. I conteggi e le frequenze descrivono quella acquisizione e possono cambiare con l'ambiente RF. Questa prova conferma il percorso di classificazione aggiornato; la presenza del pilota non implica riproduzione stereo.

Per una verifica automatica aggiuntiva con bin più piccoli:

```powershell
.venv\Scripts\python tools\verify_fm.py
```

Questo comando usa tre passate su 98–108 MHz, bin da **25 kHz**, soglia **10 dB** e almeno **due presenze**; quindi ha parametri diversi dalla prova dell'interfaccia riportata nella tabella. Salva `verification/fm_corrected_frequencies.csv` e `verification/fm_corrected_verification.json`. Non avvia l'audio senza un'opzione esplicita e non modifica le preferenze. Per aggiungere una prova di ascolto limitata nel tempo, usa per esempio `--listen-seconds 15 --volume 0.08`: viene scelta una delle FM riconosciute, riprodotta al volume indicato e arrestata al termine. La durata consentita è 0–120 secondi e il volume 0–1.

### Verifica reale dell'ascolto continuo

L'ascolto live è stato provato su Windows a **98,699485 MHz**, usando il risultato FM con pilota stereo e guadagni LNA/VGA **32/32 dB**. La ricezione diretta tramite `libhackrf` ha alimentato l'uscita **mono a 48 kHz** di PortAudio sugli altoparlanti Realtek, con volume all'8%.

| Misura della prova | Risultato |
| --- | --- |
| Durata complessiva, avvio incluso | 12,078 secondi |
| Campioni IQ elaborati a 8 MS/s | 92.600.000 |
| Campioni audio generati a 48 kHz | 555.600 |
| Campioni audio riprodotti | 550.992, circa 11,48 secondi |
| Blocchi IQ persi, campioni audio scartati, buffer audio vuoto e underflow del dispositivo | Tutti i quattro contatori a zero |
| Tempo di arresto misurato | 0,047 secondi |
| Disponibilità di HackRF dopo l'arresto | Confermata da `hackrf_info` |

Il rapporto `verification/live_hardware.json` conserva questi dati. Durante questa prova non sono state segnalate interruzioni dai contatori del flusso audio. Il numero di campioni riprodotti è distinto da quello generato perché l'arresto interrompe anche l'audio ancora in attesa nel buffer.

### Verifica stereo e RDS

La versione stereo è stata provata con HackRF One a **98,7 MHz**, LNA/VGA **32/32 dB**, uscita **a due canali, 48 kHz** e volume al **5%**, per **35,063 secondi**. Il pilota è rimasto agganciato durante la riproduzione; sono stati riprodotti **1.656.096 frame stereo**. I contatori di blocchi IQ persi, frame audio scartati, buffer audio vuoto e underflow del dispositivo sono rimasti tutti a **zero**. Anche il worker RDS ha riportato zero errori e zero blocchi scartati. L'arresto ha richiesto circa **31 ms** e `hackrf_info` ha confermato che il ricevitore era nuovamente disponibile. Rapporto: `verification/stereo_rds_live.json`.

**Nessun gruppo RDS valido è stato recuperato nella prova reale**: PI, nome stazione e RadioText sono rimasti vuoti. Anche quattro acquisizioni di 35 secondi a 98,7 e 105,1 MHz, incluse le prove a guadagni 32/40 e 40/32 dB, non hanno fornito gruppi verificati (`verification/rds_validation.json`). Queste misure confermano il funzionamento del flusso stereo e del decoder in parallelo, ma non una ricezione RDS riuscita via antenna. La separazione L/R e la decodifica dei testi sono verificate con segnali sintetici noti, rumore, errori di frequenza e cambiamenti di stazione.

Per ripetere una prova limitata nel tempo senza cambiare le preferenze:

```powershell
.venv\Scripts\python tools\verify_stereo_rds.py --frequency-mhz 98.7 --seconds 35 --volume 0.05
```

Il comando è in sola ricezione, arresta l'audio automaticamente e salva il nuovo rapporto in `verification/stereo_rds_live.json`. Il volume predefinito, se omesso, è zero; sono disponibili anche `--lna` e `--vga`.

## Riferimenti

- [HackRF One: specifiche e campo operativo](https://hackrf.readthedocs.io/en/latest/hackrf_one.html)
- [HackRF Tools: formato di hackrf_sweep e campioni IQ](https://hackrf.readthedocs.io/en/latest/hackrf_tools.html)
- [Installazione ufficiale degli strumenti](https://hackrf.readthedocs.io/en/latest/installing_hackrf_software.html)
- [Sample rate e filtri di banda](https://hackrf.readthedocs.io/en/latest/sampling_rate.html)
- [GNU Radio: demodulazione FM in quadratura](https://wiki.gnuradio.org/index.php/Quadrature_Demod)
- [GNU Radio: de-enfasi FM](https://wiki.gnuradio.org/index.php/FM_Deemphasis)
- [ITU-R BS.450: trasmissione FM mono e stereo](https://www.itu.int/rec/R-REC-BS.450/en)
- [gr-rds: struttura, offset e decodifica dei gruppi RDS](https://github.com/bastibl/gr-rds)
- [TAPR: specifica AX.25 versione 2.2](https://files.tapr.org/tech_docs/AX25/AX25.2.2.pdf)
- [ITU-R BT.470: sistemi televisivi analogici convenzionali](https://www.itu.int/rec/R-REC-BT.470/en)
