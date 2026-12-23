import {notFound} from "next/navigation";
import {SectionPage} from "../../components/pages";
export default async function Page({params}:{params:Promise<{section:string}>}) {
  const {section}=await params;
  if(!["laboratory","comparison","circuits","kernels","optimization","noise","boundaries","reports","datasets"].includes(section))notFound();
  return <SectionPage section={section}/>;
}
