// BART UI V4: Legacy IconEdition no longer mutates already branded BART panels.
// All studio panels already render their own titles and original colored headers.
// Previous code replaced <header>, removed logos and added !important CSS after mount.
// Keep extension registration stable (for ComfyUI's extension loader), but make it
// presentation-neutral. This does not touch sampling, canvas positions or backend.
import {app} from '../../scripts/app.js';
app.registerExtension({name:'BART.IconEdition',setup(){
 console.info('[BART UI V4] non-destructive headers enabled');
}});
