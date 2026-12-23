import {Slot} from "@radix-ui/react-slot";
import {clsx} from "clsx";
import {twMerge} from "tailwind-merge";
import {ButtonHTMLAttributes} from "react";

type Props=ButtonHTMLAttributes<HTMLButtonElement>&{asChild?:boolean;variant?:"primary"|"secondary"};
export function Button({asChild=false,variant="primary",className,...props}:Props) {
  const Component=asChild?Slot:"button";
  return <Component className={twMerge(clsx(variant==="primary"?"primary-btn":"secondary-btn",className))} {...props}/>;
}
