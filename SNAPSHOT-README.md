# Buildable source, recovered 20261011-132453

Recovered out of the two running containers, because the deploy directory
/home/ubuntu/bloom-rfq/ocr-service held only Dockerfile, main.py and
requirements.txt - the redactor2 package and extraction_rev2 were never in it,
and rfq-console had no build context on this host at all.

Contains every fix made on 10-11 Oct 2026 (Batches 1-6: the CID-garbled text
layer, email-image body text, product crops, drawing routing and the
unredacted drawing leak, the MARKZEFF gates, the garbled-contact patterns,
the small-logo rule, identity initials, and the LAMPING column).

    ocr-service/      redactor2/ (the redaction engine), extraction_rev2/,
                      main.py, requirements.txt
    rfq-console/      rfq_console/, requirements.txt, Dockerfile (reconstructed)

The ocr-service Dockerfile already in /home/ubuntu/bloom-rfq/ocr-service ends
in `COPY . .`, so dropping redactor2/ and extraction_rev2/ beside it is all
that is needed for a rebuild to include them.

NOT verified by an actual rebuild. Do that in a scratch tag first:
    docker build -t rfq-console:verify rfq-console/
    docker build -t ocr-service:verify ocr-service/
and diff the files against the running containers before switching over.
