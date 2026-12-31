const fs=require('fs');
const {Document,Packer,Paragraph,TextRun,Header,Footer,AlignmentType,PageNumber,TabStopType,TabStopPosition}=require('docx');
const heading=(id,name,size,level)=>({id,name,basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:'DejaVu Sans',size,bold:true,color:'142A3D'},paragraph:{spacing:{before:280,after:130},outlineLevel:level,keepNext:true,keepLines:true}});
const doc=new Document({
 creator:'Rakovskyi Dmytro',title:'ARTICLE122-R1 reference styles',
 styles:{default:{document:{run:{font:'DejaVu Serif',size:23},paragraph:{spacing:{after:140,line:290},widowControl:true}}},paragraphStyles:[
 {id:'Normal',name:'Normal',run:{font:'DejaVu Serif',size:23},paragraph:{spacing:{after:140,line:290},widowControl:true}},
 heading('Heading1','Heading 1',31,0),heading('Heading2','Heading 2',27,1),heading('Heading3','Heading 3',24,2),
 {id:'Title',name:'Title',basedOn:'Normal',run:{font:'DejaVu Sans',size:42,bold:true,color:'142A3D'},paragraph:{spacing:{before:500,after:260}}},
 {id:'Subtitle',name:'Subtitle',basedOn:'Normal',run:{font:'DejaVu Sans',size:28,color:'445568'},paragraph:{spacing:{after:260}}},
 {id:'Author',name:'Author',basedOn:'Normal',run:{size:21},paragraph:{spacing:{after:240}}},
 {id:'Abstract',name:'Abstract',basedOn:'Normal',run:{size:22},paragraph:{spacing:{line:280,after:120}}},
 {id:'Caption',name:'Caption',basedOn:'Normal',run:{font:'DejaVu Sans',size:19,italics:true},paragraph:{spacing:{after:180,before:90},keepNext:false}},
 {id:'SourceCode',name:'Source Code',basedOn:'Normal',run:{font:'DejaVu Sans Mono',size:17},paragraph:{spacing:{line:220,after:100}}},
 {id:'BlockText',name:'Block Text',basedOn:'Normal',run:{size:20},paragraph:{indent:{left:250,right:100},spacing:{line:245,after:110}}},
 {id:'Table',name:'Table',basedOn:'Normal',run:{font:'DejaVu Sans',size:18},paragraph:{spacing:{line:230,after:70}}}
 ],characterStyles:[{id:'VerbatimChar',name:'Verbatim Char',run:{font:'DejaVu Sans Mono',size:18}},{id:'Hyperlink',name:'Hyperlink',run:{color:'205D8D',underline:{}}}]},
 sections:[{properties:{page:{size:{width:11906,height:16838},margin:{top:1240,bottom:1240,left:1300,right:1300}}},headers:{default:new Header({children:[new Paragraph({alignment:AlignmentType.RIGHT,children:[new TextRun({text:'ARTICLE122-R1  |  source-verified reconstruction',font:'DejaVu Sans',size:16,color:'607080'})]})]})},footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.RIGHT,children:[new TextRun({text:'ARTICLE122-R1  •  ',size:17}),new TextRun({children:[PageNumber.CURRENT],size:17})]})]})},children:[new Paragraph('Reference styles for editable mathematical articles.')]}
 ]
});
Packer.toBuffer(doc).then(b=>fs.writeFileSync('/tmp/article122-reference.docx',b));
