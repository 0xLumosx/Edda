import {parentPort,workerData} from 'node:worker_threads';
import {scanLegacy} from './plotMigration.mjs';

parentPort.postMessage(scanLegacy(workerData));
